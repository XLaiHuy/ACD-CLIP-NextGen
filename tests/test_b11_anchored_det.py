"""Real CLIP, VisA and CUDA checks for B11 on ai1."""

import gc

import pytest
import torch
from torch.nn import functional as F

from deploy.run_b10_ablation import pixel_loss, train
from src import config as cfg
from src import data
from src.b10_bounded_decoupled import BoundedDecoupledFolded
from src.b11_anchored_det import COUNTS, AnchoredDetFolded, refresh_det_heads
from src.clip_backbone import load_frozen_clip
from src.scenario_b import restore, weights


def shared(model):
    return {
        k: v
        for k, v in weights(model).items()
        if not k.startswith(
            ("image_adapter.det_proj.", "image_adapter.det_layer_norms.")
        )
    }


@pytest.fixture(scope="module", params=list(COUNTS))
def initial(request):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg.seed_everything()
    clip, tok = load_frozen_clip(device="cuda")
    gen = torch.Generator()
    before = train.capture_rng_state(gen)
    base = BoundedDecoupledFolded(clip, tok, "B10-A").cuda()
    expected = shared(base)
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    del base
    train.restore_rng_state(before, gen)
    m = AnchoredDetFolded(clip, tok, request.param).cuda()
    assert torch.equal(cpu, torch.get_rng_state())
    assert torch.equal(gpu, torch.cuda.get_rng_state())
    actual = shared(m)
    assert actual.keys() == expected.keys()
    assert all(torch.equal(actual[k], expected[k]) for k in actual)
    yield m
    del m, clip, expected, actual
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture
def model(initial):
    state = weights(initial)
    initial.train().zero_grad(set_to_none=True)
    yield initial
    initial.train().zero_grad(set_to_none=True)
    restore(initial, state)
    refresh_det_heads(initial)


def inputs(model):
    grids = [
        torch.randn(2, 37, 1024, device="cuda", requires_grad=True) for _ in range(2)
    ]
    cls = None
    if model.use_cls:
        cls = [
            torch.randn(2, 1024, device="cuda", requires_grad=bool(i)) for i in range(2)
        ]
    text = F.normalize(torch.randn(2, 2, 768, 2, device="cuda"), dim=2).requires_grad_()
    return (grids, cls), text


@torch.no_grad()
def test_budget_and_anchor(model):
    assert model.count_trainable_parameters() == COUNTS[model.arch] == 1_478_278
    assert all(not p.requires_grad for p in model.clipmodel.parameters())
    assert not model.use_geo and not model.minimax and not model.detach_early_det
    assert model.lambda_var == 0 and model.lambda_norm_sem == 0.10
    assert model.scales() == [1.0, 1.0]
    assert model.use_cls == (model.arch == "B11-B")
    x = torch.randn(2, 37, 1024, device="cuda")
    clip = model.clipmodel.visual
    post = clip.ln_post
    h = F.layer_norm(x, (1024,), post.weight.float(), post.bias.float(), post.eps)
    for head, ln in zip(
        model.image_adapter["det_proj"], model.image_adapter["det_layer_norms"]
    ):
        assert not head.lora_B_lin.any() and not head.lora_B_nl.any()
        assert head.nl_dropout == 0 and ln.bias is None
        ref = F.layer_norm(h @ clip.proj.float(), (768,), ln.weight, None, ln.eps)
        torch.testing.assert_close(head(x, out_ln=ln), ref, atol=1e-5, rtol=0)


@torch.no_grad()
@pytest.mark.parametrize("branch", ["lin", "nl"])
def test_folded_restore(model, branch):
    features, text = inputs(model)
    for head in model.image_adapter["det_proj"]:
        head.lora_B_lin.normal_(std=0.05)
        head.lora_B_nl.normal_(std=0.05)
    direct = model.detection(features, text, 20)
    model.eval()
    old = model.detection(features, text, 20)
    torch.testing.assert_close(old, direct, atol=1e-5, rtol=0)
    ema = weights(model)
    for i in range(2):
        ema[f"image_adapter.det_proj.{i}.lora_B_{branch}"].neg_()
    restore(model, ema)
    refresh_det_heads(model)
    assert not model.training
    for head in model.image_adapter["det_proj"]:
        assert head._folded_proj is not None and head._folded_B_nl is not None
    new = model.detection(features, text, 20)
    assert (new - old).abs().max() > 1e-6
    model.train()
    torch.testing.assert_close(
        new, model.detection(features, text, 20), atol=1e-5, rtol=0
    )


def live(p):
    return p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0


def test_pooling_scale_and_routing(model):
    (grids, cls), text = inputs(model)
    with torch.no_grad():
        axis = F.normalize(text[1, ..., 1] - text[0, ..., 0], dim=-1)
        expected = []
        for i, grid in enumerate(grids):
            head = model.image_adapter["det_proj"][i]
            ln = model.image_adapter["det_layer_norms"][i]
            scores = F.cosine_similarity(head(grid, out_ln=ln), axis[:, None], dim=-1)
            value = (scores * (2 * scores).softmax(-1)).sum(-1)
            if model.use_cls:
                c = head(cls[i][:, None], out_ln=ln)[:, 0]
                value = (value + F.cosine_similarity(c, axis)) / 2
            expected.append(value)
        result = model.detection((grids, cls), text, 1)
        torch.testing.assert_close(
            result, torch.stack(expected).mean(0), rtol=0, atol=1e-6
        )
        model.axis.normal_(std=0.02)
    margin = model.detection((grids, cls), text, 20)
    scaled = model.detection((grids, cls), 5 * text, 20)
    assert (margin - scaled).abs().max() < 1e-6
    margin.sum().backward()
    assert live(grids[0]) and grids[1].grad is None and text.grad is None
    if model.use_cls:
        assert cls[1].grad is None
    for key in ("det_proj", "det_layer_norms"):
        assert all(
            any(live(p) for p in mod.parameters()) for mod in model.image_adapter[key]
        )
    assert (model.axis.grad.abs().sum(-1) > 0).all()
    assert (model.calibration.grad.abs() > 0).all()


def test_training_step(model):
    ds = data.ZSADSourceTrainDataset("VisA", phys_aug_prob=0.0)
    batch = next(
        iter(
            torch.utils.data.DataLoader(
                ds,
                batch_size=6,
                shuffle=True,
                generator=torch.Generator().manual_seed(cfg.PRIMARY_SEED),
            )
        )
    )
    mask = batch["mask"].cuda()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    opt = torch.optim.Adam(params.values(), lr=0.001)
    # At zero B, gradients to A and the gate are identically zero until B moves.
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fused, margin, norm, stages = model(
                batch["image"].cuda(), batch["class_name"], mask, 1
            )
            with torch.no_grad():
                expected = (
                    torch.stack([model.upsample(z) for z in stages]).mean(0).softmax(1)
                )
                torch.testing.assert_close(fused, expected, atol=0, rtol=0)
        seg, _ = pixel_loss(fused, mask)
        det = F.binary_cross_entropy_with_logits(
            margin.float(), batch["label"].cuda().float().flatten()
        )
        loss = seg + det + 0.10 * norm
        assert loss.isfinite()
        loss.backward()
        opt.step()
    dead = [n for n, p in params.items() if not live(p)]
    assert not dead, dead
    assert all(p.grad is None for p in model.clipmodel.parameters())


@pytest.mark.parametrize("attr", ["use_geo", "minimax", "lambda_var"])
def test_training_guard(model, monkeypatch, attr):
    monkeypatch.setattr(model, attr, 0.1 if attr == "lambda_var" else True)
    with pytest.raises(RuntimeError, match="B11 requires"):
        model(None, None, None, 1)
