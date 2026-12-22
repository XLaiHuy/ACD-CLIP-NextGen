"""Run with the real frozen ViT-L/14 and VisA on ai1."""
import gc

import pytest
import torch
from torch.nn import functional as F

from src import config as cfg, data
from deploy.run_b7_ablation import pixel_loss, train
from src.b7_unified_asymmetric import UnifiedAsymmetricFolded, geometric_consensus
from src.clip_backbone import load_frozen_clip
from src.scenario_b import Folded


def live(params):
    params = list(params)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
    return any(p.grad is not None and torch.count_nonzero(p.grad) for p in params)


@pytest.fixture(scope="module", params=["B7-A", "B7-B", "B7-C", "B7-D", "B7-E", "B7-F"])
def model(request):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg.seed_everything()
    m = UnifiedAsymmetricFolded(*load_frozen_clip(device="cuda"), request.param).cuda()
    yield m
    del m
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def batch():
    ds = data.ZSADSourceTrainDataset("VisA", phys_aug_prob=0.)
    return next(iter(torch.utils.data.DataLoader(
        ds, batch_size=6, shuffle=True, generator=torch.Generator().manual_seed(cfg.PRIMARY_SEED))))


def test_budget(model):
    assert model.count_trainable_parameters() == 2_051_076
    assert model.lambda_norm_sem == .1 and model.scales() == [1., 1.]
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
        fused, margin, norm, *aux = model(batch["image"].cuda(), batch["class_name"], mask, epoch)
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
    assert len(aux) == (2 if model.arch in ("B7-D", "B7-F") else 0)
    for p in (fused, *aux):
        assert p.shape == (6, 2, 518, 518) and p.dtype == fused.dtype
        torch.testing.assert_close(p.float().sum(1), torch.ones_like(p[:, 0]).float(), atol=.005, rtol=0)
    pix, terms = pixel_loss(fused, mask, *aux)
    assert pix.isfinite()
    if aux:
        torch.testing.assert_close(pix.detach(), .5 * (terms[0] + terms[3]) / len(mask))
        assert terms[-2:].sum() == len(mask)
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
                probs = [model.stationary([z], img_size=518, test_mode=True) for z in stages]
            else:
                up = [model.upsample(z, mode) for z in stages]
                f0 = torch.stack(up).mean(0).softmax(1)[:, 1]
                probs = [u.softmax(1)[:, 1] for u in up]
            expected = (probs[0] * probs[1]).sqrt() if model.arch in ("B7-B", "B7-C", "B7-E") else f0
            torch.testing.assert_close(out, expected, atol=1e-6, rtol=0)


@torch.no_grad()
def test_cross_stage_and_pooling(model):
    grids = [torch.randn(2, 1369, 1024, device="cuda") for _ in range(2)]
    txt = F.normalize(torch.randn(2, 2, 768, 2, device="cuda"), dim=2)
    same_stage = model.arch in ("B7-E", "B7-F")
    expected = []
    for i, g in enumerate(grids):
        axis = (txt[i, :, :, 1] - txt[i, :, :, 0] if same_stage
                else txt[1, :, :, 1] - txt[0, :, :, 0])
        d = model.image_adapter["det_layer_norms"][i](model.image_adapter["det_proj"][i](g))
        s = (F.normalize(d, dim=-1) * axis[:, None]).sum(-1)
        expected.append((s * (5 * s).softmax(-1)).sum(-1) if model.arch == "B7-C" else s.mean(-1))
    ref = torch.stack(expected).mean(0)
    torch.testing.assert_close(model.detection(grids, txt, 1), ref)
    if same_stage:
        torch.testing.assert_close(model.detection(grids, txt, 20), ref)
        return
    txt[0, :, :, 1] *= -1
    txt[1, :, :, 0] *= -1
    torch.testing.assert_close(model.detection(grids, txt, 20), ref)


def test_geometric_extremes():
    a = torch.tensor([[[[0., 0., 0.]], [[-200., 200., 1.]]]], device="cuda", requires_grad=True)
    b = torch.zeros_like(a, requires_grad=True)
    p = geometric_consensus(a, b)
    p.sum().backward()
    assert torch.isfinite(p).all() and torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()


def test_samplewise_max_and_tie():
    y = torch.zeros(3, 1, 8, 8, device="cuda")
    p = torch.tensor([.8, .2, .5], device="cuda")[:, None, None].expand(-1, 8, 8)
    first = torch.stack([1 - p, p], dim=1)
    second = first[[1, 0, 2]]
    fused = (first + second) / 2
    loss, stats = pixel_loss(fused, y, first, second)
    worst = torch.stack([first[0], second[1], first[2]])
    def risk(x):
        return train.compute_segmentation_loss(x, y, use_pos_only_dice=False)
    torch.testing.assert_close(loss, .5 * (risk(fused) + risk(worst)))
    assert stats[-2:].tolist() == [2, 1]
