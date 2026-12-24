"""Run with the real frozen ViT-L/14 and VisA on ai1."""

import gc

import pytest
import torch
from torch.nn import functional as F

from src import config as cfg, data
from deploy.run_b9_ablation import pixel_loss, train, exact_metrics
from src.b9_precision_aligned import PrecisionAlignedFolded, COUNTS, precision_weights, stage_var_loss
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
    m = PrecisionAlignedFolded(*load_frozen_clip(device="cuda"), request.param).cuda()
    params = {k: p.detach().cpu() for k, p in m.named_parameters() if p.requires_grad}
    if not initial:
        initial.update(params)
    assert params.keys() == initial.keys() and all(torch.equal(v, initial[k]) for k, v in params.items())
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
                ds, batch_size=6, shuffle=True, generator=torch.Generator().manual_seed(cfg.PRIMARY_SEED)
            )
        )
    )


@pytest.fixture(scope="module")
def initial():
    return {}


def test_budget(model):
    assert model.minimax == (model.arch == "B9-C")
    assert model.lambda_var == (0.0 if model.arch == "B9-A" else 0.05)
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
    assert stage_var_loss(stages).isfinite()
    cls = F.binary_cross_entropy_with_logits(margin.float(), batch["label"].cuda().float().flatten())
    cls.backward(retain_graph=True)
    assert live(a.parameters()) and not live(b.parameters())
    assert not live(model.text_adapter.parameters())
    for key in ("det_proj", "det_layer_norms"):
        assert all(live(m.parameters()) for m in im[key])
    assert live([model.axis]) and live([model.calibration])
    model.zero_grad(set_to_none=True)
    norm.backward(retain_graph=True)
    assert live(a.parameters()) and live(b.parameters())
    assert not live(model.text_adapter.parameters()) and not live(model.clipmodel.parameters())
    model.zero_grad(set_to_none=True)
    assert len(aux) == {"B9-C": 2}.get(model.arch, 0)
    for p in (fused, *aux):
        assert p.shape == (6, 2, 518, 518) and p.dtype == fused.dtype
        torch.testing.assert_close(
            p.float().sum(1), torch.ones_like(p[:, 0]).float(), atol=0.005, rtol=0
        )
    pix, terms = pixel_loss(fused, mask, *aux)
    assert pix.isfinite()
    base = train.compute_segmentation_loss(fused.float(), mask, use_pos_only_dice=False)
    if model.arch == "B9-C":
        torch.testing.assert_close(pix.detach(), (0.85 * terms[0] + 0.15 * terms[3]) / len(mask))
        assert terms[-2:].sum() == len(mask)
    else:
        torch.testing.assert_close(pix, base)
    pix.backward()
    for group in (im["lora_adapters"], im["seg_proj"], model.text_adapter["lora_adapters"]):
        assert len(group) == 2 and all(live(m.parameters()) for m in group)
    assert not live(model.clipmodel.parameters())
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        zero = model(batch["image"].cuda(), batch["class_name"], torch.ones_like(mask), epoch)[2]
    zero.backward()
    assert zero.item() == 0 and not live(model.parameters())


@torch.no_grad()
def test_decoders(model):
    stages = [torch.randn(3, 2, 37, 37, device="cuda", dtype=torch.bfloat16) * 5 for _ in range(2)]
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
    grids = [torch.randn(2, 1369, 1024, device="cuda", requires_grad=True) for _ in range(2)]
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
            d = model.image_adapter["det_layer_norms"][i](model.image_adapter["det_proj"][i](grid))
            scores = (F.normalize(d, dim=-1) * corrected[:, None]).sum(-1)
            pool = (scores * (2.0 * scores).softmax(1)).sum(1)
            assert not torch.allclose(pool, scores.mean(1))
            scale, bias = model.calibration[i]
            expected.append(scale.exp() * pool + bias)
    try:
        for epoch in range(1, 21):
            value = model.detection(grids, text, epoch)
            torch.testing.assert_close(value, torch.stack(expected).mean(0))
            torch.testing.assert_close(value, model.detection(grids, 5 * text, epoch), rtol=0, atol=1e-6)
            grad = torch.autograd.grad(value.sum(), [*grids, text], allow_unused=True)
            assert grad[0].abs().sum() > 0 and grad[1:] == (None, None)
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
        fused, _, _, _, *aux = model(batch["image"].cuda(), batch["class_name"], mask, 1)
        torch.testing.assert_close(fused, torch.stack(up).mean(0).softmax(1))
        for i, prob in enumerate(aux):
            torch.testing.assert_close(prob, up[i].softmax(1))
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


def test_var_identity_and_finite_constant():
    x = torch.ones(2, 2, 37, 37, device="cuda", requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    assert stage_var_loss([x, x]).item() == stage_var_loss([y, y]).item() == 0
    for v in [x, y]:
        loss = stage_var_loss([x, v])
        assert all(g.isfinite().all() for g in torch.autograd.grad(loss, [x, v]))


@pytest.mark.parametrize("c", [1e-5, 0.125, 5.0, 1e4])
def test_var_common_scale(c):
    a = torch.arange(37 * 37, device="cuda").float().view(1, 1, 37, 37)
    x = torch.cat([torch.zeros_like(a), a], 1)
    zs = [x, 2 * x]
    scaled = [c * z for z in zs]
    # The requested fixed additive epsilon breaks exact scale invariance near zero.
    torch.testing.assert_close(stage_var_loss(scaled, 1e-4 * c), stage_var_loss(zs), atol=2e-6, rtol=0)
    torch.testing.assert_close(stage_var_loss(scaled, 0), stage_var_loss(zs, 0), atol=2e-6, rtol=0)
    sd = a.double().std(unbiased=False) * c
    expected = ((sd + 1e-4) / (2 * sd + 1e-4)).log().square().float()
    torch.testing.assert_close(stage_var_loss(scaled), expected, atol=3e-6, rtol=0)
    if c >= 0.125:
        torch.testing.assert_close(stage_var_loss(scaled), stage_var_loss(zs), atol=4e-6, rtol=0)


def test_precision_single_image():
    z = torch.randn(5, 2, 2, 37, 37, device="cuda")
    z[0, 0] = 0
    z[1, 1] = 0
    z[2] = 0
    w = precision_weights(z, 2, True)
    assert ((w >= 0.25) & (w <= 0.75)).all() and (w.sum(1) == 1).all()
    assert w[:3, 1].tolist() == [0.25, 0.75, 0.5]
    for batch in ([4, 1, 3, 2, 0], [3], [0, 4], [2, 3, 3]):
        torch.testing.assert_close(precision_weights(z[batch], 2, True), w[batch], rtol=0, atol=1e-6)


def test_exact_with_ties():
    import numpy as np
    from sklearn.metrics import roc_auc_score, average_precision_score

    y = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=bool)
    x = np.array([0, 0.2, 0.7, 0.7, 0.9, 0.1, 0.7, 0.1], dtype=np.float32)
    expected = [100 * f(y, x.astype(float)) for f in (roc_auc_score, average_precision_score)]
    np.testing.assert_allclose(exact_metrics(x.copy(), y), expected, rtol=0, atol=1e-9)
