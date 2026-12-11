"""Module M4: Real 1-Batch CPU Backward, Zero-Origin FamilySafe Cap (<=0.10), & 4-View TTA Distill Tests."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))

from src.clip_backbone import load_frozen_clip
from src.config import IMG_SIZE, PRIMARY_SEED, seed_everything
from src.data import get_stratified_minibatch
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules import ZeroOriginFamilySafeAnchor, get_curriculum_keep_ratios
from src.train import train_one_step


def test_real_batch_backward_zero_origin_familysafe_and_tta_distill():
    seed_everything(PRIMARY_SEED)
    clip_model, tokenize = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(clip_model, tokenizer_fn=tokenize, use_protocops=True, proto_dim=16)
    breakdown = model.parameter_breakdown()
    assert 1_700_000 <= breakdown["total_trainable"] <= 2_220_000, f"Unexpected param count: {breakdown}"
    assert breakdown["total_trainable"] == 1_905_744, f"Expected exact 1,905,744 v8.5 A2_protocops params, got {breakdown}"

    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle", "cashew", "pcb1", "macaroni1"])
    anchor = ZeroOriginFamilySafeAnchor(model, rho=0.10)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=5e-4)

    # Real 2-image VisA batch (1 normal + 1 anomalous)
    ds = get_stratified_minibatch("VisA", n_normal=1, n_abnormal=1, seed=PRIMARY_SEED, img_size=IMG_SIZE)
    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=list(batch["class_name"]))

    model.train()
    r1, r2 = get_curriculum_keep_ratios(epoch_one_based=4, target_ratios=(0.55, 0.35))  # exercise full 55% / 35% sparse path
    model.set_keep_ratios(r1, r2)
    model.lite_protocops.set_alpha(0.20)

    # Step 1 creates parameter drift away from origin
    step1 = train_one_step(
        model,
        batch,
        "VisA",
        optimizer,
        anchor=anchor,
        anchor_lambda=0.05,
        use_tta_distill=True,
    )
    assert step1["max_effective_anchor_ratio"] <= 0.10 + 1e-6

    # Step 2 tests active Zero-Origin FamilySafe anchoring with large lambda to trigger budget capping
    step2 = train_one_step(
        model,
        batch,
        "VisA",
        optimizer,
        anchor=anchor,
        anchor_lambda=5.0,
        use_tta_distill=True,
    )
    assert step2["max_effective_anchor_ratio"] <= 0.10 + 1e-6
    assert any(
        row["effective_anchor_norm"] > 0.0
        for row in step2["budget_report"]["families"].values()
    ), "Expected active anchor gradients after Step 1 drift"

    # Verify 0 gradients on frozen CLIP backbone and finite gradients on trainable params
    for name, p in model.clipmodel.named_parameters():
        assert p.grad is None, f"Frozen CLIP parameter {name} received gradient!"
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"

    # Verify eval() folded 1-view inference on batch_size=2
    model.eval()
    with torch.no_grad():
        seg_map, det_prob = model.forward_predict(
            batch["image"],
            dataset_name="VisA",
            class_names=list(batch["class_name"]),
            test_mode=True,
        )
    assert tuple(seg_map.shape) == (2, IMG_SIZE, IMG_SIZE)
    assert tuple(det_prob.shape) == (2,)
    assert torch.isfinite(seg_map).all() and torch.isfinite(det_prob).all()
