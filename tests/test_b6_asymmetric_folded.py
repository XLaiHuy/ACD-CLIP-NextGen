"""Run with the real frozen ViT-L/14 and VisA on ai1."""
import gc

import pytest
import torch
from torch.nn import functional as F

from src import config as cfg, data
from deploy.run_b6_ablation import pixel_loss
from src.b6_asymmetric_folded import HierarchicallyAsymmetricFolded
from src.clip_backbone import load_frozen_clip
from src.scenario_b import Folded, ScenarioB


def live(params):
    params = list(params)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
    return any(p.grad is not None and torch.count_nonzero(p.grad) for p in params)


@pytest.fixture(scope="module", params=["B6-A", "B6-B", "B6-C"])
def model(request):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg.seed_everything()
    m = HierarchicallyAsymmetricFolded(*load_frozen_clip(device="cuda"), request.param).cuda()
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
    expected = {"B6-A": 2446860, "B6-B": 2051076, "B6-C": 2446860}
    assert model.count_trainable_parameters() == expected[model.arch]
    assert model.lambda_norm_sem == .1 and model.scales() == [1., 1.]
    assert not model.axis.any() and not model.calibration.any()
    assert ("vision_text_gate" in model.image_adapter) == (model.arch != "B6-B")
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
    assert len(aux) == (2 if model.arch == "B6-C" else 0)
    for p in (fused, *aux):
        assert p.shape == (6, 2, 518, 518) and p.dtype == fused.dtype
        torch.testing.assert_close(p.float().sum(1), torch.ones_like(p[:, 0]).float(), atol=.005, rtol=0)
    pix, terms = pixel_loss(fused, mask, *aux)
    assert pix.isfinite()
    if aux:
        torch.testing.assert_close(pix, terms @ terms.new_tensor([.5, .25, .25]))
    pix.backward()
    for group in (im["lora_adapters"], im["seg_proj"], model.text_adapter["lora_adapters"]):
        assert len(group) == 2 and all(live(m.parameters()) for m in group)
    assert not live(model.clipmodel.parameters())
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        zero = model(batch["image"].cuda(), batch["class_name"], torch.ones_like(mask), epoch)[2]
    zero.backward()
    assert zero.item() == 0 and not live(model.parameters())


class ConstantGate(torch.nn.Module):
    def forward(self, x):
        return x.new_tensor([0., -torch.inf, -torch.inf, 0.]).expand(*x.shape[:-1], 4)


@pytest.mark.parametrize("amp", [False, True])
@torch.no_grad()
def test_static_parity(batch, amp):
    a, b = [HierarchicallyAsymmetricFolded(*load_frozen_clip(device="cuda"), arch).cuda().eval()
            for arch in ("B6-A", "B6-B")]
    b.load_state_dict({k: v for k, v in a.state_dict().items() if "vision_text_gate" not in k})
    a.image_adapter["vision_text_gate"] = torch.nn.ModuleList([ConstantGate(), ConstantGate()])
    x = batch["image"][:2].cuda()
    names = batch["class_name"][:2]
    with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
        a.cache = b.cache = {n: a.prototype("VisA", n, x.device) for n in names}
        t = torch.stack([a.cache[n] for n in names], 1)
        opts = dict(dataset_name="VisA", class_names=names, test_mode=True, force_dense=True,
                    extra_decoder_modes=("stationary_multiscale",))
        tol = .01 if amp else 1e-5
        seg = a.visual(x, False)[2]
        torch.testing.assert_close(a.stage_logits(seg, t), b.stage_logits(seg, t), atol=tol, rtol=0)
        torch.testing.assert_close(ScenarioB.forward_predict(a, x, **opts),
                                   b.forward_predict(x, **opts), atol=tol, rtol=0)
