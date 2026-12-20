"""Run with the real frozen ViT-L/14 and VisA on ai1."""
import gc

import pytest
import torch
from torch.nn import functional as F

from src import config as cfg, data
from src.b3_asymmetric_folded import AsymmetricFolded
from src.b5_text_protected_folded import TextProtectedFolded
from src.clip_backbone import load_frozen_clip
from src.scenario_b import Folded, ScenarioB, normal_loss


def live(params):
    params = list(params)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
    return any(p.grad is not None and torch.count_nonzero(p.grad) for p in params)


@pytest.fixture(scope="module", params=["B5-1", "B5-2"])
def model(request):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg.seed_everything()
    m = TextProtectedFolded(*load_frozen_clip(device="cuda"), request.param).cuda()
    yield m
    del m
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def batch():
    ds = data.ZSADSourceTrainDataset("VisA", phys_aug_prob=0.)
    return next(iter(torch.utils.data.DataLoader(
        ds, batch_size=6, shuffle=True, generator=torch.Generator().manual_seed(cfg.PRIMARY_SEED))))


def test_budget_and_initialization(model):
    assert model.lambda_norm_sem == .10
    assert model.scales() == [1., 1.]
    assert all(isinstance(x, Folded) for x in model.image_adapter["lora_adapters"])
    if model.arch == "B5-1":
        assert model.count_trainable_parameters() == 2_445_320
        assert not hasattr(model, "calibration") and not hasattr(model, "axis")
    else:
        assert model.count_trainable_parameters() == 2_446_860
        assert model.axis.shape == (2, 768) and model.calibration.shape == (2, 2)
        assert not model.axis.any() and not model.calibration.any()


@pytest.mark.parametrize("epoch", [1, 20])
def test_routing(model, batch, epoch):
    model.train()
    model.zero_grad(set_to_none=True)
    mask = batch["mask"].cuda()
    adapters = model.image_adapter["lora_adapters"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        seg, margin, norm = model(batch["image"].cuda(), batch["class_name"], mask, epoch)
    cls = F.binary_cross_entropy_with_logits(margin.float(), batch["label"].cuda().float().flatten())
    cls.backward(retain_graph=True)
    for adapter, head in zip(adapters, model.image_adapter["det_proj"]):
        assert all(live(b.parameters()) for b in adapter.blocks)
        assert live(head.parameters())
    assert live(model.text_adapter.parameters()) == (model.arch == "B5-1")
    if model.arch == "B5-2":
        assert live([model.axis]) and live([model.calibration])
    assert not live(model.clipmodel.parameters())
    model.zero_grad(set_to_none=True)
    norm.backward(retain_graph=True)
    assert norm.isfinite() and norm > 0
    assert all(live(a.parameters()) for a in adapters)
    assert not live(model.text_adapter.parameters())
    assert not live(model.clipmodel.parameters())
    model.zero_grad(set_to_none=True)
    seg[:, 1].mean().backward()
    assert live(model.text_adapter.parameters())
    model.zero_grad(set_to_none=True)


def test_mask_excludes_any_positive_pixel(model):
    x = torch.randn(1, 4, 8, device="cuda", requires_grad=True)
    ref = torch.randn_like(x, requires_grad=True)
    mask = torch.zeros(1, 1, 28, 28, device="cuda")
    mask[..., 1, 1] = 1
    n = normal_loss(x, ref, mask)
    torch.testing.assert_close(n, (1-F.cosine_similarity(x[:, 1:], ref[:, 1:], dim=-1)).mean())
    n.backward()
    assert not x.grad[:, 0].any() and x.grad[:, 1:].abs().sum() > 0
    assert ref.grad is None
    x.grad = None
    all_positive = normal_loss(x, ref, torch.ones_like(mask))
    all_positive.backward()
    assert all_positive.item() == 0 and not x.grad.any()


@torch.no_grad()
def test_parent_parity(model):
    cfg.seed_everything()
    parent = (AsymmetricFolded(*load_frozen_clip(device="cuda"), "R1")
              if model.arch == "B5-1" else ScenarioB(*load_frozen_clip(device="cuda"), "B-B"))
    parent = parent.cuda().eval()
    parent.load_state_dict(model.state_dict(), strict=True)
    grids = [torch.randn(2, 49, 1024, device="cuda") for _ in range(2)]
    text = torch.randn(2, 2, 768, 2, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for epoch in (1, 20):
            torch.testing.assert_close(model.detection(grids, text, epoch),
                                       parent.detection(grids, text, epoch), atol=0, rtol=0)
