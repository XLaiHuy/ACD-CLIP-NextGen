"""Proposition 1: Exact Re-parameterization & Weight Folding Parity Tests (< 1e-5 FP32)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))

from src.clip_backbone import load_frozen_clip
from src.config import IMG_SIZE, PRIMARY_SEED, seed_everything
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules import CLIPAnchoredLowRankHead, DWRepConvLoRA, FactorizedKeyProj


def test_dw_rep_conv_lora_reparameterization_parity():
    seed_everything(PRIMARY_SEED)
    for cfg in (
        dict(lora_rank=16, lora_alpha=2.0, use_silu=False, use_bias=False, use_id_branch=False),
        dict(lora_rank=16, lora_alpha=2.0, use_silu=True, use_bias=True, use_id_branch=True),
    ):
        mod = DWRepConvLoRA(c_in=1024, c_out=1024, **cfg)
        with torch.no_grad():
            mod.lora_A.normal_(0.0, 0.05)
            mod.lora_B.normal_(0.0, 0.05)
            mod.dw_3x3.weight.normal_(0.0, 0.1)
            if mod.dw_3x3.bias is not None:
                mod.dw_3x3.bias.normal_(0.0, 0.02)
            mod.dw_5x5.weight.normal_(0.0, 0.1)
            if mod.dw_5x5.bias is not None:
                mod.dw_5x5.bias.normal_(0.0, 0.02)
            if mod.id_scale is not None:
                mod.id_scale.uniform_(0.5, 1.5)

        x = torch.randn(37 * 37, 2, 1024, dtype=torch.float32)
        mod.train(False)
        mod.clear_reparameterized()
        with torch.no_grad():
            y_unfolded = mod(x)
            mod.reparameterize()
            y_folded = mod(x)

        max_diff = float((y_unfolded - y_folded).abs().max().item())
        assert max_diff < 1e-5, f"DWRepConvLoRA folding diff {max_diff} >= 1e-5 for {cfg}"


def test_clip_anchored_head_and_factorized_k_parity():
    seed_everything(PRIMARY_SEED)
    ln_post = torch.nn.LayerNorm(1024)
    base_proj = torch.randn(1024, 768) * 0.02
    head = CLIPAnchoredLowRankHead(ln_post, base_proj, rank=32, alpha=32.0)
    k_proj = FactorizedKeyProj(text_dim=768, attn_dim=128, rank=56)

    with torch.no_grad():
        # Force non-zero lora_B so folding parity is genuinely tested
        head.lora_A.normal_(0.0, 0.05)
        head.lora_B.normal_(0.0, 0.05)
        k_proj.k_down.weight.normal_(0.0, 0.05)
        k_proj.k_up.weight.normal_(0.0, 0.05)
        if k_proj.k_up.bias is not None:
            k_proj.k_up.bias.normal_(0.0, 0.02)

    x = torch.randn(2, 64, 1024, dtype=torch.float32)
    t = torch.randn(2, 3, 768, dtype=torch.float32)

    head.train(False)
    head.clear_folded()
    k_proj.train(False)
    k_proj.clear_folded()
    with torch.no_grad():
        h_unfolded = head(x)
        head.fold_weights()
        h_folded = head(x)

        k_unfolded = k_proj(t)
        k_proj.fold_weights()
        k_folded = k_proj(t)

    assert float((h_unfolded - h_folded).abs().max().item()) < 1e-5
    assert float((k_unfolded - k_folded).abs().max().item()) < 1e-5


def test_full_model_end_to_end_folded_eval_parity():
    seed_everything(PRIMARY_SEED)
    clip_model, tokenize = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(
        clip_model, tokenizer_fn=tokenize, use_protocops=True, text_mode="cached_stage_align"
    ).eval()

    # Perturb non-zero weights on all foldable adapters
    with torch.no_grad():
        for dw in model.dw_adapters:
            dw.lora_B.normal_(0.0, 0.03)
            if dw.dw_3x3.bias is not None:
                dw.dw_3x3.bias.normal_(0.0, 0.01)
            if dw.dw_5x5.bias is not None:
                dw.dw_5x5.bias.normal_(0.0, 0.01)
        for h in list(model.task_heads.seg_proj) + list(model.task_heads.det_proj):
            h.lora_B.normal_(0.0, 0.03)
            if h.lora_B_nl is not None:
                h.lora_B_nl.normal_(0.0, 0.03)
            if h.bias_A_nl is not None:
                h.bias_A_nl.normal_(0.0, 0.02)
        for kp in model.attn_gateway.vision_text_k:
            if kp.k_up.bias is not None:
                kp.k_up.bias.normal_(0.0, 0.01)
        model.lite_protocops.out_proj.weight.normal_(0.0, 0.02)

    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)

    with torch.no_grad():
        model.set_folded_eval(False)
        seg_unfolded, det_unfolded = model.forward_predict(
            x, dataset_name="VisA", class_names=["candle"], test_mode=True
        )
        model.set_folded_eval(True)
        seg_folded, det_folded = model.forward_predict(
            x, dataset_name="VisA", class_names=["candle"], test_mode=True
        )

    seg_diff = float((seg_unfolded - seg_folded).abs().max().item())
    det_diff = float((det_unfolded - det_folded).abs().max().item())
    assert seg_diff < 1e-5, f"Full model seg folding parity diff {seg_diff} >= 1e-5"
    assert det_diff < 1e-5, f"Full model det folding parity diff {det_diff} >= 1e-5"
