"""Proposition 2 (+log N_merged Softmax Perturbation) & Zero Sink Leakage Tests."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))

from src.clip_backbone import load_frozen_clip
from src.config import IMG_SIZE, PRIMARY_SEED, seed_everything
from src.modules.sink_safe_pruning import (
    build_proportional_attn_mask,
    inpaint_sink_tokens_3x3,
    sink_excluded_hybrid_det_pool,
)


def test_proposition2_proportional_bias_on_real_vit_block():
    """Verify exact equivalence at eps_bg = 0 with +log(N_merged) vs Omega(1) failure without it."""
    seed_everything(PRIMARY_SEED)
    clip_model, _ = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    block = clip_model.visual.transformer.resblocks[8].eval()

    n_keep = 480
    for n_merged in (10, 100, 479, 890):
        kept = torch.randn(n_keep, 1, 1024)
        bg_proto = torch.randn(1, 1, 1024)
        bg_repeated = bg_proto.expand(n_merged, 1, 1024)

        x_dense = torch.cat([kept, bg_repeated], dim=0)  # [n_keep + n_merged, 1, 1024]
        x_sparse = torch.cat([kept, bg_proto], dim=0)    # [n_keep + 1, 1, 1024]
        bias_mask = build_proportional_attn_mask(
            x_sparse.shape[0], n_merged, device=x_sparse.device, dtype=x_sparse.dtype
        )

        with torch.no_grad():
            y_dense, attn_dense = block(x_dense, attn_mask=None)
            y_prop, attn_prop = block(x_sparse, attn_mask=bias_mask)
            y_naive, attn_naive = block(x_sparse, attn_mask=None)

        # Kept-token output difference
        prop_out_diff = float((y_dense[:n_keep] - y_prop[:n_keep]).abs().max().item())
        naive_out_diff = float((y_dense[:n_keep] - y_naive[:n_keep]).abs().max().item())

        # Aggregated attention mass on kept tokens + summed merged background mass
        dense_bg_mass = attn_dense[:, :n_keep, n_keep:].sum(dim=-1, keepdim=True)
        dense_eff_attn = torch.cat([attn_dense[:, :n_keep, :n_keep], dense_bg_mass], dim=-1)
        prop_l1 = float((dense_eff_attn - attn_prop[:, :n_keep, :]).abs().sum(dim=-1).max().item())
        naive_l1 = float((dense_eff_attn - attn_naive[:, :n_keep, :]).abs().sum(dim=-1).max().item())

        assert prop_l1 < 1e-6, f"N={n_merged}: +log(N) attention L1 error {prop_l1} >= 1e-6"
        assert prop_out_diff < 1e-5, f"N={n_merged}: +log(N) output diff {prop_out_diff} >= 1e-5"
        if n_merged >= 100:
            assert naive_l1 > 0.15, f"Expected naive merge Omega(1) error for N={n_merged}, got {naive_l1}"
            assert naive_out_diff > prop_out_diff * 100.0


def test_zero_sink_token_leakage_in_seg_and_det():
    seed_everything(PRIMARY_SEED)
    bsz, n_tokens, dim = 2, 1369, 768
    seg = torch.randn(bsz, n_tokens, dim, requires_grad=True)
    det = torch.randn(bsz, n_tokens, dim, requires_grad=True)
    salience = torch.rand(bsz, n_tokens)
    sink_mask = torch.zeros(bsz, n_tokens, dtype=torch.bool)
    sink_mask[0, [0, 38, 500, 1368]] = True
    sink_mask[1, [15, 200, 777, 1000]] = True

    seg_clean = inpaint_sink_tokens_3x3(seg, sink_mask)
    det_pool = sink_excluded_hybrid_det_pool(det, sink_mask, salience, topk=68)

    # Check exact 0.0 gradient on sink positions
    (seg_clean.sum() + det_pool.sum()).backward()
    assert float(seg.grad[sink_mask].abs().max().item()) == 0.0
    assert float(det.grad[sink_mask].abs().max().item()) == 0.0

    # Check exact 0.0 value difference under +1000.0 sink corruption
    seg_corrupt = seg.detach().clone()
    det_corrupt = det.detach().clone()
    seg_corrupt[sink_mask] += 1000.0
    det_corrupt[sink_mask] += 1000.0

    with torch.no_grad():
        seg_clean_c = inpaint_sink_tokens_3x3(seg_corrupt, sink_mask)
        det_pool_c = sink_excluded_hybrid_det_pool(det_corrupt, sink_mask, salience, topk=68)

    assert float((seg_clean.detach() - seg_clean_c).abs().max().item()) == 0.0
    assert float((det_pool.detach() - det_pool_c).abs().max().item()) == 0.0
