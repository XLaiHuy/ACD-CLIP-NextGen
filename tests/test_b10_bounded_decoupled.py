"""Run with the real frozen ViT-L/14 and VisA on ai1."""

import gc

import pytest
import torch
from torch.nn import functional as F

from src import config as cfg, data
from deploy.run_b10_ablation import pixel_loss, train, exact_metrics, RULES
from src.b9_precision_aligned import PrecisionAlignedFolded, precision_weights
from src.b10_bounded_decoupled import BoundedDecoupledFolded, COUNTS, bounded_scale
from src.clip_backbone import load_frozen_clip
from src.scenario_b import Folded


def live(params):
    params = list(params)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
    return any(p.grad is not None and torch.count_nonzero(p.grad) for p in params)


@pytest.fixture(scope="module", params=list(COUNTS))
def model(request, initial):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg.seed_everything()
    clip, tok = load_frozen_clip(device="cuda")
    rng = train.capture_rng_state(torch.Generator())
    if not initial:
        baseline = PrecisionAlignedFolded(clip, tok, "B9-A").cuda()
        initial.update(
            {
                k: p.detach().cpu()
                for k, p in baseline.named_parameters()
                if p.requires_grad
            }
        )
        del baseline
        train.restore_rng_state(rng, torch.Generator())
    m = BoundedDecoupledFolded(clip, tok, request.param).cuda()
    params = {k: p.detach().cpu() for k, p in m.named_parameters() if p.requires_grad}
    assert params.keys() == initial.keys() and all(
        torch.equal(v, initial[k]) for k, v in params.items()
    )
    yield m
    del m
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def batch():
    ds = data.ZSADSourceTrainDataset("VisA", phys_aug_prob=0.0)
    return next(
        iter(
            torch.utils.data.DataLoader(
                ds,
                batch_size=6,
                shuffle=True,
                generator=torch.Generator().manual_seed(cfg.PRIMARY_SEED),
            )
        )
    )


@pytest.fixture(scope="module")
def initial():
    return {}


def test_budget(model):
    assert model.minimax == (model.arch != "B10-A")
    assert model.lambda_var == 0.0
    assert model.detach_early_det == (model.arch == "B10-C")
    assert model.count_trainable_parameters() == 2_051_076
    assert model.lambda_norm_sem == 0.1 and model.scales() == [1.0, 1.0]
    assert not model.use_geo and model.axis.shape == (2, 768)
    assert model.calibration.shape == (2, 2)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 2_051_076
    assert all(not p.requires_grad for p in model.clipmodel.parameters())
    assert not model.axis.any() and not model.calibration.any()
    assert "vision_text_gate" not in model.image_adapter
    assert all(isinstance(a, Folded) for a in model.image_adapter["lora_adapters"])


@pytest.mark.parametrize("epoch", [1, 20])
def test_gradients(model, batch, epoch):
    model.train()
    model.zero_grad(set_to_none=True)
    mask = batch["mask"].cuda()
    mask[..., :64, :] = 1
    mask[..., -64:, :] = 0
    im = model.image_adapter
    a, b = im["lora_adapters"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fused, margin, norm, stages, *aux = model(
            batch["image"].cuda(), batch["class_name"], mask, epoch
        )
    assert margin.abs().max() <= 1
    assert len(stages) == 2
    cls = F.binary_cross_entropy_with_logits(
        margin.float(), batch["label"].cuda().float().flatten()
    )
    cls.backward(retain_graph=True)
    assert live(a.parameters()) == (model.arch != "B10-C") and not live(b.parameters())
    assert not live(model.text_adapter.parameters())
    for key in ("det_proj", "det_layer_norms"):
        assert all(live(m.parameters()) for m in im[key])
    assert live([model.axis]) and live([model.calibration])
    model.zero_grad(set_to_none=True)
    norm.backward(retain_graph=True)
    assert live(a.parameters()) and live(b.parameters())
    assert not live(model.text_adapter.parameters()) and not live(
        model.clipmodel.parameters()
    )
    model.zero_grad(set_to_none=True)
    assert len(aux) == (2 if model.minimax else 0)
    for p in (fused, *aux):
        assert p.shape == (6, 2, 518, 518) and p.dtype == fused.dtype
        torch.testing.assert_close(
            p.float().sum(1), torch.ones_like(p[:, 0]).float(), atol=0.005, rtol=0
        )
    pix, terms = pixel_loss(fused, mask, *aux)
    assert pix.isfinite()
    base = train.compute_segmentation_loss(fused.float(), mask, use_pos_only_dice=False)
    if model.arch != "B10-A":
        torch.testing.assert_close(
            pix.detach(), (0.85 * terms[0] + 0.15 * terms[3]) / len(mask)
        )
        assert terms[-2:].sum() == len(mask)
    else:
        torch.testing.assert_close(pix, base)
    total = pix + cls + 0.1 * norm
    total.backward()
    dead = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and not live([p])
    ]
    assert not dead, dead
    for group in (
        im["lora_adapters"],
        im["seg_proj"],
        model.text_adapter["lora_adapters"],
    ):
        assert len(group) == 2 and all(live(m.parameters()) for m in group)
    assert not live(model.clipmodel.parameters())
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        zero = model(
            batch["image"].cuda(), batch["class_name"], torch.ones_like(mask), epoch
        )[2]
    zero.backward()
    assert zero.item() == 0 and not live(model.parameters())


@torch.no_grad()
def test_decoders(model):
    stages = [
        torch.randn(3, 2, 37, 37, device="cuda", dtype=torch.bfloat16) * 5
        for _ in range(2)
    ]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for mode in ("Industrial", "Medical", "agnostic"):
            out = model.decode(stages, mode)
            if mode == "agnostic":
                f0 = model.stationary(stages, img_size=518, test_mode=True)
            else:
                up = [model.upsample(z, mode) for z in stages]
                f0 = torch.stack(up).mean(0).softmax(1)[:, 1]
            torch.testing.assert_close(out, f0, atol=1e-6, rtol=0)


def test_detection_all_epochs(model):
    grids = [
        torch.randn(2, 1369, 1024, device="cuda", requires_grad=True) for _ in range(2)
    ]
    text = F.normalize(torch.randn(2, 2, 768, 2, device="cuda"), dim=2).requires_grad_()
    with torch.no_grad():
        model.axis.normal_()
        model.calibration.copy_(torch.tensor([[0.2, 0.3], [-0.1, 0.1]], device="cuda"))
        expected = []
        for i, grid in enumerate(grids):
            axis = text[1, ..., 1] - text[0, ..., 0]
            direction = F.normalize(axis, dim=-1)
            u = model.axis[i]
            v = u - (direction * u).sum(-1, keepdim=True) * direction
            corrected = F.normalize(
                direction + v * torch.rsqrt(1 + (v * v).sum(-1, keepdim=True)), dim=-1
            )
            d = model.image_adapter["det_layer_norms"][i](
                model.image_adapter["det_proj"][i](grid)
            )
            scores = (F.normalize(d, dim=-1) * corrected[:, None]).sum(-1)
            pool = (scores * (2.0 * scores).softmax(1)).sum(1)
            assert not torch.allclose(pool, scores.mean(1))
            scale, bias = model.calibration[i]
            expected.append(
                (0.5 + 2 * torch.sigmoid(scale - 1.0986122886681098)) * pool + bias
            )
    try:
        for epoch in range(1, 21):
            value = model.detection(grids, text, epoch)
            torch.testing.assert_close(value, torch.stack(expected).mean(0))
            torch.testing.assert_close(
                value, model.detection(grids, 5 * text, epoch), rtol=0, atol=1e-6
            )
            model.zero_grad(set_to_none=True)
            for q in [*grids, text]:
                q.grad = None
            value.sum().backward()
            if model.arch == "B10-C":
                assert grids[0].grad is None
            else:
                assert grids[0].grad.abs().sum() > 0
            assert grids[1].grad is None and text.grad is None
            for i in range(2):
                for key in ("det_proj", "det_layer_norms"):
                    assert all(
                        live([p]) for p in model.image_adapter[key][i].parameters()
                    )
                assert model.axis.grad[i].abs().sum() > 0
                assert model.calibration.grad[i].abs().min() > 0
    finally:
        with torch.no_grad():
            model.axis.zero_()
            model.calibration.zero_()


def test_training_fusion_and_auxiliary(model, batch, monkeypatch):
    up = []
    original = model.upsample

    def record(logit):
        out = original(logit)
        up.append(out)
        return out

    monkeypatch.setattr(model, "upsample", record)
    mask = batch["mask"].cuda()
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fused, _, _, _, *aux = model(
            batch["image"].cuda(), batch["class_name"], mask, 1
        )
        torch.testing.assert_close(fused, torch.stack(up).mean(0).softmax(1))
        for i, prob in enumerate(aux):
            torch.testing.assert_close(prob, up[i].softmax(1))
    monkeypatch.setattr(model, "lambda_var", 0.05)
    with pytest.raises(RuntimeError, match="lambda_var"):
        model(None, None, None, 1)
    monkeypatch.setattr(model, "lambda_var", 0.0)
    monkeypatch.setattr(model, "use_geo", True)
    with pytest.raises(RuntimeError, match="F0"):
        model(batch["image"].cuda(), batch["class_name"], mask, 20)


def test_samplewise_max_and_tie():
    y = torch.zeros(3, 1, 8, 8, device="cuda")
    p = torch.tensor([0.8, 0.2, 0.5], device="cuda")[:, None, None].expand(-1, 8, 8)
    first = torch.stack([1 - p, p], dim=1)
    second = first[[1, 0, 2]]
    fused = (first + second) / 2
    loss, stats = pixel_loss(fused, y, first, second)

    def risk(x, target):
        return train.compute_segmentation_loss(x, target, use_pos_only_dice=False)

    worst = torch.stack([risk(x[None], y[:1]) for x in (first[0], second[1], first[2])])
    torch.testing.assert_close(loss, 0.85 * risk(fused, y) + 0.15 * worst.mean())
    assert stats[-2:].tolist() == [2, 1]


def test_bounds_and_gradients():
    x = torch.linspace(-100, 100, 2001, device="cuda").requires_grad_()
    s = bounded_scale(x)
    assert bounded_scale(torch.tensor(0.0, device="cuda")).item() == 1.0
    assert ((s > 0.5) & (s < 2.5)).all()
    assert (s.diff() >= 0).all() and (s[900:1100].diff() > 0).all()
    torch.testing.assert_close(
        s, 0.5 + 2 * torch.sigmoid(x - 1.0986122886681098), atol=5e-7, rtol=0
    )
    s.sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad > 0).all()
    z = x.detach().double() - 1.0986122886681098
    torch.testing.assert_close(
        x.grad,
        (2 * torch.sigmoid(z) * torch.sigmoid(-z)).float(),
        atol=1e-44,
        rtol=2e-6,
    )
    assert RULES == ("F0", "G2", "IVW-G2-Std-p1", "BIVW-Std-p2", "BIVW-G2-Std-p2")


def test_precision_single_image():
    z = torch.randn(5, 2, 2, 37, 37, device="cuda")
    z[0, 0] = 0
    z[1, 1] = 0
    z[2] = 0
    w = precision_weights(z, 2, True)
    assert ((w >= 0.25) & (w <= 0.75)).all() and (w.sum(1) == 1).all()
    assert w[:3, 1].tolist() == [0.25, 0.75, 0.5]
    for batch in ([4, 1, 3, 2, 0], [3], [0, 4], [2, 3, 3]):
        torch.testing.assert_close(
            precision_weights(z[batch], 2, True), w[batch], rtol=0, atol=1e-6
        )


def test_exact_with_ties():
    import numpy as np
    from sklearn.metrics import roc_auc_score, average_precision_score

    y = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=bool)
    x = np.array([0, 0.2, 0.7, 0.7, 0.9, 0.1, 0.7, 0.1], dtype=np.float32)
    expected = [
        100 * f(y, x.astype(float)) for f in (roc_auc_score, average_precision_score)
    ]
    np.testing.assert_allclose(exact_metrics(x.copy(), y), expected, rtol=0, atol=1e-9)
