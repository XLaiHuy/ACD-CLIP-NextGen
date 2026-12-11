"""Verification suite for v9.0-OrthoUnit (unit-axis ortho diff, calibrator, prob-space decoder, strict=True ckpts, 5-step VisA)."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))
BENCHMARK_SCRIPTS_DIR = NEXTGEN_ROOT / "skills" / "zsad-benchmark" / "scripts"
if str(BENCHMARK_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_SCRIPTS_DIR))
SCRIPTS_DIR = NEXTGEN_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import diagnose_dev_checkpoint as diag_mod
import run_benchmark as run_mod
from src.clip_backbone import load_frozen_clip
from src.config import CLIP_SHA256, IMG_SIZE, NUM_THREADS, PARAM_REDUCTION_MIN_X, PRIMARY_SEED, seed_everything
from src.data import ZSADSourceTrainDataset
from src.evaluate import load_model_from_checkpoint
from src.model import SparseSubProtoCoPSACDCLIP, UnitAxisSegLogitCalibrator
from src.modules import ScaleAdaptiveDualKernelDecoder, ZeroOriginFamilySafeAnchor
from src.train import (
    CHECKPOINT_SCHEMA_VERSION,
    _seed_dataloader_worker,
    build_optimizer,
    set_soft_prompt_trainable,
    train_one_step,
    validate_resume_contract,
)


@pytest.fixture(scope="module")
def clip_bundle():
    seed_everything(PRIMARY_SEED, num_threads=2)
    return load_frozen_clip(img_size=IMG_SIZE, device="cpu")


def _v90_arm_cfg() -> dict:
    """Frozen v9.0-OrthoUnit configuration preserved as a strict backward-compat regression test."""
    return {
        "text_mode": "internal_lora_softprompt",
        "use_vv_seg": False,
        "vv_mode": "hybrid19",
        "image_levels": [8, 16, 24],
        "text_levels": [4, 8, 12],
        "keep_ratios": (1.0, 1.0),
        "pruning_layers": None,
        "decoder_mode": "stationary_multiscale",
        "blur_in_train": False,
        "prob_space_smoothing": True,
        "decoder_bounded_gates": False,
        "decoder_mid_kernel": 5,
        "decoder_mid_sigma": 0.9,
        "unit_axis_seg_head": True,
        "ortho_seg_diff": True,
        "use_seg_prior_bias": False,
        "seg_calib_init_scale": 10.0,
        "seg_calib_init_bias": 2.5,
        "seg_calib_max_scale": 25.0,
        "seg_calib_min_bias": 0.0,
        "seg_calib_max_bias": 8.0,
        "propagate_merged_bg": True,
        "n_bg_clusters": 4,
        "bg_cluster_mode": "spherical_kmeans",
        "t0_mode": "clip_proj",
        "text_anchor_mode": "carrier_diff",
        "text_cone_margin": 0.78,
        "text_gram_weight": 0.50,
        "text_stage_uniform": True,
        "hybrid_alpha_max": 0.20,
        "use_protocops": False,
        "proto_dim": 16,
        "boq_num_queries": 0,
        "mask_sinks_in_sparse_attn": False,
        "use_vlad": False,
        "det_logit_scale": 2.5,
        "use_dcs": True,
        "shared_simplex": True,
        "q_bias": False,
        "use_cosine_qk": True,
        "dw_lora_rank": 16,
        "dw_lora_alpha": 1.0,
        "dw_trust_mu": 2.5,
        "dw_max_w": 0.50,
        "smooth_dw_gate": True,
        "dw_use_silu": False,
        "dw_use_bias": False,
        "dw_use_id": False,
        "head_nl_negative_slope": 0.1,
        "stage_ln_clip_last_only": False,
        "post_ln_head_mode": False,
        "seg_stage2_post_ln": False,
        "seg_gamma_w0_inits": (0.05, 0.05, 0.50),
        "det_gamma_w0_inits": (0.05, 0.05, 0.35),
        "seg_gamma_w0_mins": (0.0, 0.0, 0.30),
        "det_gamma_w0_mins": (0.0, 0.0, 0.25),
        "nl_gate_max": 0.45,
        "attn_dim": 64,
        "scan_dim": 32,
        "key_rank": 32,
        "attn_tau": 0.80,
        "text_adapt_weight": 0.20,
        "text_trust_mu": 2.5,
        "text_max_w": 0.35,
        "use_tta_distill": False,
        "use_hpa_dsr": True,
        "hpa_dsr_lambda": 0.05,
        "use_inter_pmax": True,
        "inter_pmax_lambda": 0.25,
        "use_pos_only_dice": True,
        "use_squared_dice": True,
        "use_logit_norm_cap": True,
        "logit_norm_cap_lambda": 0.40,
        "logit_norm_cap_norm_cap": -3.2,
        "logit_norm_cap_norm_weight": 0.20,
        "logit_norm_cap_inter_margin": 3.2,
        "anchor_mode": "epoch3",
        "anchor_lambda": 0.002,
        "anchor_lora_a": False,
        "anchor_text_and_qk": False,
        "lr_gamma": 0.85,
        "weight_decay": 1e-4,
        "keep_schedule": "fixed_eval",
    }


def _build_v9_model(clip_model, tokenize, arm_cfg: dict) -> SparseSubProtoCoPSACDCLIP:
    return SparseSubProtoCoPSACDCLIP(
        clip_model,
        tokenizer_fn=tokenize,
        use_vv_seg=arm_cfg["use_vv_seg"],
        vv_mode=arm_cfg["vv_mode"],
        image_levels=arm_cfg["image_levels"],
        text_levels=arm_cfg["text_levels"],
        dw_lora_rank=arm_cfg["dw_lora_rank"],
        dw_lora_alpha=arm_cfg["dw_lora_alpha"],
        dw_trust_mu=arm_cfg["dw_trust_mu"],
        dw_max_w=arm_cfg["dw_max_w"],
        smooth_dw_gate=arm_cfg["smooth_dw_gate"],
        dw_use_silu=arm_cfg["dw_use_silu"],
        dw_use_bias=arm_cfg["dw_use_bias"],
        dw_use_id=arm_cfg["dw_use_id"],
        head_nl_negative_slope=arm_cfg["head_nl_negative_slope"],
        stage_ln_clip_last_only=arm_cfg["stage_ln_clip_last_only"],
        post_ln_head_mode=arm_cfg["post_ln_head_mode"],
        seg_stage2_post_ln=arm_cfg["seg_stage2_post_ln"],
        seg_gamma_w0_inits=arm_cfg["seg_gamma_w0_inits"],
        det_gamma_w0_inits=arm_cfg["det_gamma_w0_inits"],
        seg_gamma_w0_mins=arm_cfg["seg_gamma_w0_mins"],
        det_gamma_w0_mins=arm_cfg["det_gamma_w0_mins"],
        nl_gate_max=arm_cfg["nl_gate_max"],
        text_mode=arm_cfg["text_mode"],
        text_adapt_weight=arm_cfg["text_adapt_weight"],
        text_trust_mu=arm_cfg["text_trust_mu"],
        text_max_w=arm_cfg["text_max_w"],
        text_anchor_mode=arm_cfg["text_anchor_mode"],
        text_cone_margin=arm_cfg["text_cone_margin"],
        text_gram_weight=arm_cfg["text_gram_weight"],
        text_stage_uniform=arm_cfg["text_stage_uniform"],
        hybrid_alpha_max=arm_cfg["hybrid_alpha_max"],
        attn_dim=arm_cfg["attn_dim"],
        scan_dim=arm_cfg["scan_dim"],
        key_rank=arm_cfg["key_rank"],
        attn_tau=arm_cfg["attn_tau"],
        use_dcs=arm_cfg["use_dcs"],
        shared_simplex=arm_cfg["shared_simplex"],
        q_bias=arm_cfg["q_bias"],
        use_cosine_qk=arm_cfg["use_cosine_qk"],
        pruning_layers=arm_cfg["pruning_layers"],
        keep_ratios=arm_cfg["keep_ratios"],
        decoder_mode=arm_cfg["decoder_mode"],
        blur_in_train=arm_cfg["blur_in_train"],
        prob_space_smoothing=arm_cfg["prob_space_smoothing"],
        decoder_bounded_gates=arm_cfg["decoder_bounded_gates"],
        decoder_mid_kernel=arm_cfg["decoder_mid_kernel"],
        decoder_mid_sigma=arm_cfg["decoder_mid_sigma"],
        unit_axis_seg_head=arm_cfg["unit_axis_seg_head"],
        ortho_seg_diff=arm_cfg["ortho_seg_diff"],
        use_seg_prior_bias=arm_cfg["use_seg_prior_bias"],
        seg_calib_init_scale=arm_cfg["seg_calib_init_scale"],
        seg_calib_init_bias=arm_cfg["seg_calib_init_bias"],
        seg_calib_max_scale=arm_cfg["seg_calib_max_scale"],
        seg_calib_min_bias=arm_cfg["seg_calib_min_bias"],
        seg_calib_max_bias=arm_cfg["seg_calib_max_bias"],
        propagate_merged_bg=arm_cfg["propagate_merged_bg"],
        n_bg_clusters=arm_cfg["n_bg_clusters"],
        bg_cluster_mode=arm_cfg["bg_cluster_mode"],
        t0_mode=arm_cfg["t0_mode"],
        use_protocops=arm_cfg["use_protocops"],
        proto_dim=arm_cfg["proto_dim"],
        boq_num_queries=arm_cfg["boq_num_queries"],
        mask_sinks_in_sparse_attn=arm_cfg["mask_sinks_in_sparse_attn"],
        use_vlad=arm_cfg["use_vlad"],
        det_logit_scale=arm_cfg["det_logit_scale"],
    )


def _make_v9_payload(model: SparseSubProtoCoPSACDCLIP, arm_cfg: dict, *, arm_name: str = "A5_full") -> dict:
    arch_cfg = model.get_architecture_config()
    arch_cfg["keep_ratios_eval"] = list(arm_cfg["keep_ratios"])
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "source_dataset": "VisA",
        "dataset": "VisA",
        "epoch": 1,
        "epochs_total": 12,
        "seed": PRIMARY_SEED,
        "arm_name": arm_name,
        "code_sha256": "deadbeef_v90",
        "manifest_sha256": "cafebabe_v90",
        "keep_schedule": arm_cfg["keep_schedule"],
        "use_tta_distill": bool(arm_cfg["use_tta_distill"]),
        "tta_start_epoch": 11,
        "use_hpa_dsr": bool(arm_cfg["use_hpa_dsr"]),
        "use_inter_pmax": bool(arm_cfg["use_inter_pmax"]),
        "inter_pmax_lambda": float(arm_cfg["inter_pmax_lambda"]),
        "lambda_text_anchor": float(arm_cfg.get("lambda_text_anchor", 0.25)),
        "anchor_mode": str(arm_cfg["anchor_mode"]),
        "amp": True,
        "amp_dtype": "bf16",
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
        **arch_cfg,
        "backbone_sha256": CLIP_SHA256,
        "state_dict": model.adapter_state_dict(),
    }


def test_v90_unit_axis_gram_schmidt_gradient_invariance_fp32_and_bf16(clip_bundle):
    """1. Unit-axis Gram-Schmidt invariance: d(d_hat)/d||diff|| == 0 & exact t0_bar orthogonality in FP32 & BF16."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v90_arm_cfg()
    model = _build_v9_model(cm, tok, arm_cfg).train()

    seg_tok = F.normalize(torch.randn(2, 16, 768), dim=-1)
    t0_bar = F.normalize(torch.randn(2, 768), dim=-1)
    raw_dir = torch.randn(2, 768)
    perp_dir = F.normalize(raw_dir - (raw_dir * t0_bar).sum(dim=-1, keepdim=True) * t0_bar, dim=-1)
    t_norm = F.normalize(torch.randn(2, 768), dim=-1)

    for use_bf16 in (False, True):
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        atol = 2e-2 if use_bf16 else 1e-5

        # Inject strong carrier component along t0_bar -> exact Gram-Schmidt removal
        t_anom_clean = t_norm + 0.45 * perp_dir
        t_anom_leaky = t_norm + 0.45 * perp_dir + 3.5 * t0_bar
        t_anom_scaled = t_norm + 5.0 * (0.45 * perp_dir) + 1.75 * t0_bar

        fused_clean = torch.stack([t_norm, t_anom_clean], dim=-1)
        fused_leaky = torch.stack([t_norm, t_anom_leaky], dim=-1)
        fused_scaled = torch.stack([t_norm, t_anom_scaled], dim=-1)

        with torch.amp.autocast("cpu", dtype=dtype, enabled=use_bf16):
            l_clean = model.compute_stage_seg_logits(0, seg_tok.to(dtype), fused_clean.to(dtype), t0_bar=t0_bar.to(dtype))
            l_leaky = model.compute_stage_seg_logits(0, seg_tok.to(dtype), fused_leaky.to(dtype), t0_bar=t0_bar.to(dtype))
            l_scaled = model.compute_stage_seg_logits(0, seg_tok.to(dtype), fused_scaled.to(dtype), t0_bar=t0_bar.to(dtype))

        assert l_clean.dtype == torch.float32 and torch.isfinite(l_clean).all()
        assert torch.allclose(l_clean, l_leaky, atol=atol), f"Carrier leakage in bf16={use_bf16}"
        assert torch.allclose(l_clean, l_scaled, atol=atol), f"Radial scale dependence in bf16={use_bf16}"

        # Direct Jacobian check inside autocast: dL / d(diff_perp) must have zero component along d_hat and t0_bar
        tb_unit = F.normalize(t0_bar.to(dtype).float(), dim=-1)
        diff_param = (0.45 * perp_dir + 0.8 * tb_unit).clone().detach().requires_grad_(True)
        fused_grad_in = torch.stack([t_norm.detach(), t_norm.detach() + diff_param], dim=-1)
        with torch.amp.autocast("cpu", dtype=dtype, enabled=use_bf16):
            logits_g = model.compute_stage_seg_logits(0, seg_tok.to(dtype), fused_grad_in, t0_bar=tb_unit)
        (logits_g[..., 1] * torch.linspace(0.1, 1.5, 16).view(1, 16)).sum().backward()
        g = diff_param.grad.float()
        assert torch.isfinite(g).all()
        diff_q_perp = F.normalize(diff_param.detach() - (diff_param.detach() * tb_unit).sum(dim=-1, keepdim=True) * tb_unit, dim=-1)
        radial_grad = (g * diff_q_perp).sum(dim=-1).abs().max().item()
        euler_grad = (g * diff_param.detach()).sum(dim=-1).abs().max().item()
        carrier_grad = (g * tb_unit).sum(dim=-1).abs().max().item()
        assert radial_grad < 1e-5, f"Non-zero radial grad dL/d||diff_perp|| (bf16={use_bf16}): {radial_grad}"
        assert euler_grad < 1e-5, f"Non-zero Euler radial grad dL/d||diff|| (bf16={use_bf16}): {euler_grad}"
        assert carrier_grad < 1e-5, f"Non-zero carrier grad along t0_bar (bf16={use_bf16}): {carrier_grad}"


def test_v90_calibrator_bounds_and_calib_clip_independence(clip_bundle):
    """2. UnitAxisSegLogitCalibrator v9.0 vs legacy bounds & independent calib_clip bucket in train_one_step."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    # Legacy defaults preserved
    cal_legacy = UnitAxisSegLogitCalibrator(n_groups=3)
    s_leg, b_leg = cal_legacy.scale_and_bias(0)
    assert abs(float(s_leg.item()) - 5.0) < 1e-5 and abs(float(b_leg.item()) - 1.0) < 1e-5
    with torch.no_grad():
        cal_legacy.log_scale.fill_(10.0)
        cal_legacy.bias.fill_(-5.0)
    assert abs(float(cal_legacy.scale_and_bias(0)[0].item()) - 20.0) < 1e-5
    assert abs(float(cal_legacy.scale_and_bias(0)[1].item()) - (-1.0)) < 1e-5
    with torch.no_grad():
        cal_legacy.bias.fill_(12.0)
    assert abs(float(cal_legacy.scale_and_bias(0)[1].item()) - 4.0) < 1e-5

    # v9.0 bounds: (10.0, 2.5, 25.0, 0.0, 8.0)
    cal_v9 = UnitAxisSegLogitCalibrator(
        n_groups=3, init_scale=10.0, init_bias=2.5, max_scale=25.0, min_bias=0.0, max_bias=8.0
    )
    for g in range(3):
        sg, bg = cal_v9.scale_and_bias(g)
        assert abs(float(sg.item()) - 10.0) < 1e-5
        assert abs(float(bg.item()) - 2.5) < 1e-5
    with torch.no_grad():
        cal_v9.log_scale.fill_(10.0)
        cal_v9.bias.fill_(-3.0)
    assert abs(float(cal_v9.scale_and_bias(0)[0].item()) - 25.0) < 1e-5
    assert abs(float(cal_v9.scale_and_bias(0)[1].item()) - 0.0) < 1e-5
    with torch.no_grad():
        cal_v9.log_scale.fill_(-10.0)
        cal_v9.bias.fill_(20.0)
    assert abs(float(cal_v9.scale_and_bias(0)[0].item()) - 1.0) < 1e-5
    assert abs(float(cal_v9.scale_and_bias(0)[1].item()) - 8.0) < 1e-5

    # Independent calib_clip bucket in train_one_step
    cm, tok = clip_bundle
    arm_cfg = _v90_arm_cfg()
    model = _build_v9_model(cm, tok, arm_cfg).train()
    opt = build_optimizer(model, lr=1e-3, text_lr=1.5e-4, soft_prompt_lr=5e-5, weight_decay=1e-4)
    batch = {
        "image": torch.randn(2, 3, IMG_SIZE, IMG_SIZE),
        "mask": torch.zeros(2, 1, IMG_SIZE, IMG_SIZE),
        "label": torch.tensor([0, 1], dtype=torch.long),
        "class_name": ["candle", "pcb1"],
    }
    batch["mask"][1, 0, 200:230, 200:230] = 1.0

    calib_ids = {id(p) for n, p in model.named_parameters() if n.startswith("seg_logit_calib.")}
    seen_buckets: list[set[int]] = []
    orig_clip = nn.utils.clip_grad_norm_

    def _spy_clip(params, max_norm, *args, **kwargs):
        p_list = list(params)
        seen_buckets.append({id(p) for p in p_list})
        return orig_clip(p_list, max_norm, *args, **kwargs)

    with patch("src.train.nn.utils.clip_grad_norm_", side_effect=_spy_clip):
        stats = train_one_step(
            model,
            batch,
            "VisA",
            opt,
            anchor=None,
            use_tta_distill=False,
            use_hpa_dsr=True,
            hpa_dsr_lambda=0.05,
            use_inter_pmax=True,
            inter_pmax_lambda=0.25,
            use_pos_only_dice=True,
            use_squared_dice=True,
            use_logit_norm_cap=True,
            logit_norm_cap_lambda=0.40,
            logit_norm_cap_norm_cap=-3.2,
            logit_norm_cap_norm_weight=0.20,
            logit_norm_cap_inter_margin=3.2,
        )
    assert not stats["skipped_nonfinite"]
    calib_buckets = [b for b in seen_buckets if b & calib_ids]
    assert len(calib_buckets) == 1, f"Expected seg_logit_calib in exactly 1 clip bucket, got {len(calib_buckets)}"
    assert calib_buckets[0] == calib_ids, "calib_clip bucket must contain ONLY seg_logit_calib params"


def test_v90_prob_space_stationary_decoder_peak_retention():
    """3. Stationary 5x5@0.9 + 3x3@0.6 prob-space decoder: 0 trainable params, no train blur, peak retention vs 9x9."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    dec_v9 = ScaleAdaptiveDualKernelDecoder(
        fine_kernel=3,
        fine_sigma=0.6,
        mid_kernel=5,
        mid_sigma=0.9,
        decoder_mode="stationary_multiscale",
        blur_in_train=False,
        bounded_gates=False,
        prob_space_smoothing=True,
    )
    assert sum(p.numel() for p in dec_v9.parameters() if p.requires_grad) == 0

    dec_9x9 = ScaleAdaptiveDualKernelDecoder(
        decoder_mode="fixed_9x9",
        blur_in_train=True,
        bounded_gates=False,
        prob_space_smoothing=False,
    )

    # Small 2x2 defect (+3.0 margin) surrounded by -3.5 background on 37x37 grid
    margin = torch.full((1, 1, 37, 37), -3.5)
    margin[0, 0, 18:20, 18:20] = 3.0
    stage_logits = [torch.cat([-0.5 * margin, 0.5 * margin], dim=1) for _ in range(3)]

    dec_v9.train()
    tr_probs = dec_v9(stage_logits, img_size=IMG_SIZE, test_mode=False, return_probs=True)
    assert tr_probs.shape == (1, 2, IMG_SIZE, IMG_SIZE)
    assert float(tr_probs[:, 1].amax().item()) > 0.94  # unblurred softmax(3.0) ~= 0.9526

    dec_v9.eval()
    dec_9x9.eval()
    with torch.no_grad():
        ev_v9 = dec_v9(stage_logits, img_size=IMG_SIZE, test_mode=True)
        ev_9x9 = dec_9x9(stage_logits, img_size=IMG_SIZE, test_mode=True)
    assert ev_v9.shape == (1, IMG_SIZE, IMG_SIZE)
    assert 0.0 <= float(ev_v9.min().item()) and float(ev_v9.max().item()) <= 1.0
    pmax_v9 = float(ev_v9.amax().item())
    pmax_9x9 = float(ev_9x9.amax().item())
    assert pmax_v9 > pmax_9x9 + 0.15, f"Expected strong peak retention vs 9x9 logit blur: v9={pmax_v9:.4f} vs 9x9={pmax_9x9:.4f}"


def test_v90_canonical_param_budget_zero_dead_params_and_legacy_defaults(clip_bundle):
    """4. v9.0-OrthoUnit canonical config == 1,856,481 (<=2.22M), 0 dead params; legacy defaults == 1,905,744."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle

    # Legacy default construction unchanged
    m_legacy_a2 = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, use_protocops=True, proto_dim=16)
    assert m_legacy_a2.parameter_breakdown()["total_trainable"] == 1_905_744
    assert m_legacy_a2.get_architecture_config()["arch_version"] == "v8.5-HybridVV"

    # Canonical v9.0-OrthoUnit from A5_full
    arm_cfg = _v90_arm_cfg()
    model = _build_v9_model(cm, tok, arm_cfg)
    bd = model.parameter_breakdown()
    assert bd["total_trainable"] == 1_856_481, f"Expected exact 1,856,481 v9.0 params, got {bd}"
    assert bd["active_requires_grad"] == 1_856_481
    assert bd["total_trainable"] <= 11_110_000 / PARAM_REDUCTION_MIN_X
    assert bd["total_trainable"] <= 2_220_000
    assert model.get_architecture_config()["arch_version"] == "v9.0-OrthoUnit"

    # Verify 0 dead params after 2 steps with hybrid_alpha > 0 and dfg_beta > 0
    model.train()
    model.internal_text.set_hybrid_alpha(arm_cfg["hybrid_alpha_max"])
    model.attn_gateway.set_dfg_beta(0.25)
    opt = build_optimizer(model, lr=1e-3, text_lr=1.5e-4, soft_prompt_lr=5e-5, weight_decay=1e-4)
    set_soft_prompt_trainable(model, opt, True)
    batch = {
        "image": torch.randn(2, 3, IMG_SIZE, IMG_SIZE),
        "mask": torch.zeros(2, 1, IMG_SIZE, IMG_SIZE),
        "label": torch.tensor([0, 1], dtype=torch.long),
        "class_name": ["candle", "pcb1"],
    }
    batch["mask"][1, 0, 200:230, 200:230] = 1.0
    s1 = train_one_step(model, batch, "VisA", opt, anchor=None, use_tta_distill=False, use_hpa_dsr=True, hpa_dsr_lambda=0.05)
    s2 = train_one_step(model, batch, "VisA", opt, anchor=None, use_tta_distill=False, use_hpa_dsr=True, hpa_dsr_lambda=0.05)
    assert not s1["skipped_nonfinite"] and not s2["skipped_nonfinite"]

    allow = set(model.adapter_parameter_names())
    dead_grads = [
        n for n, p in sorted(model.named_parameters()) if n in allow and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)
    ]
    zero_norms = [
        n for n, p in sorted(model.named_parameters()) if n in allow and float(p.detach().float().norm().item()) == 0.0
    ]
    assert not dead_grads, f"Dead gradients on step 2: {dead_grads}"
    assert not zero_norms, f"Zero-norm trainable params after 2 steps: {zero_norms}"


def test_v90_precache_raw_t0_zero_eval_text_calls_and_folded_parity(clip_bundle):
    """5. precache_dataset_prototypes populates _raw_t0_cache, 0 eval Text calls, and folded eval parity < 1e-5."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v90_arm_cfg()
    model = _build_v9_model(cm, tok, arm_cfg).eval()
    with torch.no_grad():
        for dw in model.dw_adapters:
            dw.lora_B.normal_(0.0, 0.02)
        for h in list(model.task_heads.seg_proj) + list(model.task_heads.det_proj):
            h.lora_B_lin.normal_(0.0, 0.02)
            h.lora_B_nl.normal_(0.0, 0.02)
        for kp in model.attn_gateway.vision_text_k:
            kp.k_up.weight.normal_(0.0, 0.02)

    calls = {"resblock0": 0, "tok_emb": 0}
    hk_rb = cm.transformer.resblocks[0].register_forward_hook(
        lambda _m, _i, _o: calls.__setitem__("resblock0", calls["resblock0"] + 1)
    )
    hk_te = cm.token_embedding.register_forward_hook(
        lambda _m, _i, _o: calls.__setitem__("tok_emb", calls["tok_emb"] + 1)
    )
    try:
        imgs = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)

        # Unfolded eval: set_folded_eval(False) BEFORE precache_dataset_prototypes (matching evaluate_dataset)
        model.set_folded_eval(False)
        model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle", "pcb1"])
        assert ("VisA", "candle") in model._raw_t0_cache
        assert ("VisA", "pcb1") in model._raw_t0_cache
        assert calls["resblock0"] > 0 and calls["tok_emb"] > 0, f"Spy hooks did not fire during precache: {calls}"

        calls["resblock0"] = 0
        calls["tok_emb"] = 0
        with torch.no_grad():
            seg_u, det_u = model.forward_predict(imgs, dataset_name="VisA", class_names=["candle", "pcb1"], test_mode=True)
        assert calls["resblock0"] == 0 and calls["tok_emb"] == 0, f"Unfolded eval called Text Encoder: {calls}"

        # Folded eval: set_folded_eval(True) BEFORE precache_dataset_prototypes (set_folded_eval clears _eval_cache)
        model.set_folded_eval(True)
        model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle", "pcb1"])
        assert calls["resblock0"] > 0 and calls["tok_emb"] > 0, f"Spy hooks did not fire during 2nd precache: {calls}"

        calls["resblock0"] = 0
        calls["tok_emb"] = 0
        with torch.no_grad():
            seg_f, det_f = model.forward_predict(imgs, dataset_name="VisA", class_names=["candle", "pcb1"], test_mode=True)
        assert calls["resblock0"] == 0 and calls["tok_emb"] == 0, f"Folded eval called Text Encoder: {calls}"
        assert float((seg_u - seg_f).abs().max().item()) < 1e-5
        assert float((det_u - det_f).abs().max().item()) < 1e-5
    finally:
        hk_rb.remove()
        hk_te.remove()


def test_v90_strict_load_all_four_historical_checkpoints(clip_bundle):
    """6. load_model_from_checkpoint(..., strict=True) passes on v8.3, v8.4, v8.4b, and v8.5 checkpoints."""
    cm, tok = clip_bundle
    expected = [
        ("outputs/stage2_v8_3_rootfixed/adapter_e12.pth", 2_143_327),
        ("outputs/stage2_v8_4_tier2/adapter_e12.pth", 2_143_327),
        ("outputs/stage2_v8_4b_dualvv/adapter_e15.pth", 1_839_954),
        ("outputs/stage2_v8_5_hybridvv/adapter_e12.pth", 1_856_480),
    ]
    for rel_path, expected_params in expected:
        ckpt_path = NEXTGEN_ROOT / rel_path
        assert ckpt_path.exists(), f"Missing historical checkpoint: {ckpt_path}"
        with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
            loaded, _ = load_model_from_checkpoint(ckpt_path, target_dataset="BTAD", device="cpu")
        bd = loaded.parameter_breakdown()
        assert bd["total_trainable"] == expected_params, f"{rel_path}: expected {expected_params}, got {bd}"


def test_v90_ckpt_roundtrip_resume_contract_cuda_gate_and_diagnose_t0bar(clip_bundle, tmp_path: Path):
    """7. v9.0 save/load strict=True, validate_resume_contract parity/rejection, cmd_cuda_gate kwargs & diagnose t0_bar_s."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v90_arm_cfg()
    model = _build_v9_model(cm, tok, arm_cfg).eval()
    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])

    payload = _make_v9_payload(model, arm_cfg)
    ckpt_p = tmp_path / "v90_roundtrip.pth"
    torch.save(payload, ckpt_p)
    with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
        loaded, _ = load_model_from_checkpoint(ckpt_p, target_dataset="MVTec", device="cpu")
    assert loaded.get_architecture_config()["arch_version"] == "v9.0-OrthoUnit"
    assert loaded.parameter_breakdown()["total_trainable"] == 1_856_481
    assert loaded.seg_logit_calib.max_scale == 25.0 and loaded.seg_logit_calib.min_bias == 0.0
    assert loaded.decoder.mid_kernel == 5 and abs(loaded.decoder.mid_sigma - 0.9) < 1e-6

    x_test = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    loaded.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
    with torch.no_grad():
        s0, d0 = model.forward_predict(x_test, dataset_name="VisA", class_names=["candle"], test_mode=True)
        s1, d1 = loaded.forward_predict(x_test, dataset_name="VisA", class_names=["candle"], test_mode=True)
    assert float((s0 - s1).abs().max().item()) < 1e-6
    assert float((d0 - d1).abs().max().item()) < 1e-6

    # validate_resume_contract passes on matching v9.0 payload and rejects v9.0 mismatches
    arch_cfg = model.get_architecture_config()
    arch_cfg["keep_ratios_eval"] = list(arm_cfg["keep_ratios"])
    validate_resume_contract(
        payload,
        dataset="VisA",
        seed=PRIMARY_SEED,
        arm_name="A5_full",
        code_sha="deadbeef_v90",
        manifest_sha="cafebabe_v90",
        arch_cfg=arch_cfg,
        keep_schedule=arm_cfg["keep_schedule"],
        use_amp=True,
        amp_dtype="bf16",
        use_tta_distill=False,
        tta_start_epoch=11,
        use_hpa_dsr=True,
        use_inter_pmax=True,
        inter_pmax_lambda=0.25,
        lambda_text_anchor=0.25,
        anchor_mode="epoch3",
    )
    for bad_key, bad_val in (
        ("arch_version", "v8.5-HybridVV"),
        ("decoder_mid_kernel", 7),
        ("decoder_mid_sigma", 1.0),
        ("seg_calib_init_scale", 5.0),
        ("seg_calib_max_bias", 4.0),
        ("seg_gamma_w0_mins", [0.0, 0.0, 0.35]),
        ("det_gamma_w0_mins", [0.0, 0.0, 0.15]),
        ("use_inter_pmax", False),
        ("anchor_mode", "epoch2"),
    ):
        bad_payload = dict(payload)
        bad_payload[bad_key] = bad_val
        with pytest.raises(ValueError, match=bad_key):
            validate_resume_contract(
                bad_payload,
                dataset="VisA",
                seed=PRIMARY_SEED,
                arm_name="A5_full",
                code_sha="deadbeef_v90",
                manifest_sha="cafebabe_v90",
                arch_cfg=arch_cfg,
                keep_schedule=arm_cfg["keep_schedule"],
                use_amp=True,
                amp_dtype="bf16",
                use_tta_distill=False,
                tta_start_epoch=11,
                use_hpa_dsr=True,
                use_inter_pmax=True,
                inter_pmax_lambda=0.25,
                lambda_text_anchor=0.25,
                anchor_mode="epoch3",
            )

    # cmd_cuda_gate forwards all v9.0 kwargs to SparseSubProtoCoPSACDCLIP
    class _FakeA15(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4))

        def parameters(self, recurse=True):
            return [self.w]

        def forward(self, x):
            bsz = x.shape[0]
            return [torch.ones(bsz, 4, 768)] * 3, [torch.ones(bsz, 4, 768)] * 3

        def vision_text_fusion_gate_seg(self, sf, t_rep, test_mode=True, domain="Industrial"):
            return torch.zeros(sf.shape[1], 8, 8)

    class _FakeCand(nn.Module):
        captured: dict = {}

        def __init__(self, _cm, **kw):
            super().__init__()
            _FakeCand.captured = dict(kw)
            self.p = nn.Parameter(torch.zeros(2))
            self.pruning_layers = (16, 20)

        def precache_dataset_prototypes(self, *args, **kwargs):
            pass

        def trainable_parameters(self):
            return [self.p]

        def forward_predict(self, x, **kwargs):
            return torch.zeros(x.shape[0], 8, 8), torch.zeros(x.shape[0])

    fake_batch = [{"image": torch.zeros(3, 8, 8), "class_name": "candle"} for _ in range(4)]
    gate_args = types.SimpleNamespace(
        arm_name="A5_full",
        batch_sizes=[4],
        warmup=1,
        iters=1,
        runs_path=tmp_path / "gate_v90_runs.jsonl",
    )
    with patch.object(
        run_mod,
        "parse_arm_model_kwargs",
        return_value=arm_cfg,
    ), patch.object(
        run_mod,
        "_build_ref_baseline_model",
        side_effect=lambda *a, **k: (_FakeA15(), lambda m, ds, dev: {"candle": torch.ones(3, 768, 2)}),
    ), patch.object(
        run_mod,
        "load_frozen_clip",
        return_value=(nn.Identity(), lambda s: s),
    ), patch.object(
        run_mod,
        "SparseSubProtoCoPSACDCLIP",
        side_effect=lambda c_m, **kw: _FakeCand(c_m, **kw),
    ), patch.object(
        run_mod,
        "get_stratified_minibatch",
        return_value=fake_batch,
    ):
        rc = run_mod.cmd_cuda_gate(gate_args)
    assert rc == 2
    assert _FakeCand.captured["use_vv_seg"] is False
    assert _FakeCand.captured["unit_axis_seg_head"] is True
    assert _FakeCand.captured["ortho_seg_diff"] is True
    assert _FakeCand.captured["use_seg_prior_bias"] is False
    assert _FakeCand.captured["seg_gamma_w0_inits"] == (0.05, 0.05, 0.50)
    assert _FakeCand.captured["det_gamma_w0_inits"] == (0.05, 0.05, 0.35)
    assert _FakeCand.captured["seg_gamma_w0_mins"] == (0.0, 0.0, 0.30)
    assert _FakeCand.captured["det_gamma_w0_mins"] == (0.0, 0.0, 0.25)
    assert _FakeCand.captured["seg_calib_init_scale"] == 10.0
    assert _FakeCand.captured["seg_calib_init_bias"] == 2.5
    assert _FakeCand.captured["seg_calib_max_scale"] == 25.0
    assert _FakeCand.captured["seg_calib_min_bias"] == 0.0
    assert _FakeCand.captured["seg_calib_max_bias"] == 8.0
    assert _FakeCand.captured["decoder_mode"] == "stationary_multiscale"
    assert _FakeCand.captured["blur_in_train"] is False
    assert _FakeCand.captured["prob_space_smoothing"] is True
    assert _FakeCand.captured["decoder_bounded_gates"] is False
    assert _FakeCand.captured["decoder_mid_kernel"] == 5
    assert _FakeCand.captured["decoder_mid_sigma"] == 0.9
    assert _FakeCand.captured["seg_stage2_post_ln"] is False
    assert _FakeCand.captured["dw_max_w"] == 0.50
    assert _FakeCand.captured["text_max_w"] == 0.35
    assert _FakeCand.captured["attn_tau"] == 0.80

    # diagnose_dev_checkpoint._collect_telemetry computes non-None unit-norm t0_bar_s even when unit_axis_seg_head=True
    class _TinyVisADs(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return {
                "image": torch.zeros(3, IMG_SIZE, IMG_SIZE),
                "mask": torch.zeros(1, IMG_SIZE, IMG_SIZE),
                "label": 0,
                "class_name": "candle",
                "file_name": f"synthetic_{idx}.png",
            }

    seen_t0_bars: list[torch.Tensor | None] = []
    orig_compute_seg = model.compute_stage_seg_logits

    def _spy_compute_seg(s_idx, seg_tok, fused_text, t0_bar=None, **kwargs):
        seen_t0_bars.append(None if t0_bar is None else t0_bar.detach().clone())
        return orig_compute_seg(s_idx, seg_tok, fused_text, t0_bar=t0_bar, **kwargs)

    with patch.object(diag_mod, "iter_test_datasets_by_class", return_value=[("candle", _TinyVisADs())]):
        model.compute_stage_seg_logits = _spy_compute_seg
        try:
            tele = diag_mod._collect_telemetry(model, "VisA", torch.device("cpu"))
        finally:
            model.compute_stage_seg_logits = orig_compute_seg
    assert tele["weights"]["arch_version"] == "v9.0-OrthoUnit"
    # 3 calls from forward_predict + 3 calls from diagnostic loop = 6 calls, all with non-None unit-norm t0_bar
    assert len(seen_t0_bars) == 6
    for tb in seen_t0_bars:
        assert tb is not None and tb.shape == (2, 768)
        assert torch.allclose(tb.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_v90_five_step_real_visa_cpu_probe_and_ckpt_parity(clip_bundle, tmp_path: Path):
    """8. 5-step real-VisA CPU probe (bsz=2): finite losses/grads, non-zero calib grads, anchor<=0.10, 0 CLIP grads, strict=True parity."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v90_arm_cfg()
    model = _build_v9_model(cm, tok, arm_cfg).train()
    model.precache_dataset_prototypes("VisA", torch.device("cpu"))

    optimizer = build_optimizer(
        model,
        lr=1e-3,
        text_lr=1.5e-4,
        soft_prompt_lr=5e-5,
        weight_decay=arm_cfg["weight_decay"],
    )
    anchor = ZeroOriginFamilySafeAnchor(model, rho=0.10)

    dl_gen = torch.Generator()
    dl_gen.manual_seed(PRIMARY_SEED)
    train_ds = ZSADSourceTrainDataset("VisA", img_size=IMG_SIZE, phys_aug_prob=0.25)
    loader = DataLoader(
        train_ds,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        worker_init_fn=_seed_dataloader_worker,
        generator=dl_gen,
    )

    model.internal_text.set_hybrid_alpha(arm_cfg["hybrid_alpha_max"])
    set_soft_prompt_trainable(model, optimizer, True)
    model.attn_gateway.set_dfg_beta(0.15)

    it = iter(loader)
    step_logs: list[dict] = []
    for step_idx in range(1, 6):
        batch = next(it)
        if step_idx == 3:
            anchor.snapshot_current_as_origin(
                model,
                anchor_all_visual=True,
                epoch=3,
                anchor_lora_a=arm_cfg["anchor_lora_a"],
                anchor_text_and_qk=arm_cfg["anchor_text_and_qk"],
            )
        stats = train_one_step(
            model,
            batch,
            "VisA",
            optimizer,
            anchor=(anchor if step_idx >= 3 else None),
            anchor_lambda=arm_cfg["anchor_lambda"],
            lambda_text_anchor=0.25,
            use_tta_distill=arm_cfg["use_tta_distill"],
            use_hpa_dsr=arm_cfg["use_hpa_dsr"],
            hpa_dsr_lambda=arm_cfg["hpa_dsr_lambda"],
            use_inter_pmax=arm_cfg["use_inter_pmax"],
            inter_pmax_lambda=arm_cfg["inter_pmax_lambda"],
            use_pos_only_dice=arm_cfg["use_pos_only_dice"],
            use_squared_dice=arm_cfg["use_squared_dice"],
            use_logit_norm_cap=arm_cfg["use_logit_norm_cap"],
            logit_norm_cap_lambda=arm_cfg["logit_norm_cap_lambda"],
            logit_norm_cap_norm_cap=arm_cfg["logit_norm_cap_norm_cap"],
            logit_norm_cap_norm_weight=arm_cfg["logit_norm_cap_norm_weight"],
            logit_norm_cap_inter_margin=arm_cfg["logit_norm_cap_inter_margin"],
        )
        assert not stats["skipped_nonfinite"], f"Step {step_idx} skipped non-finite"
        for lk in ("task_loss", "loss_seg", "loss_det", "loss_hpa", "loss_inter_pmax", "loss_text_anchor"):
            assert torch.isfinite(torch.tensor(stats[lk])), f"Non-finite {lk} at step {step_idx}: {stats[lk]}"
        assert stats["max_effective_anchor_ratio"] <= 0.10 + 1e-6
        step_logs.append(stats)

    assert step_logs[-1]["max_effective_anchor_ratio"] <= 0.10 + 1e-6
    assert model.seg_logit_calib.log_scale.grad is not None and float(model.seg_logit_calib.log_scale.grad.abs().max().item()) > 0.0
    assert model.seg_logit_calib.bias.grad is not None and float(model.seg_logit_calib.bias.grad.abs().max().item()) > 0.0

    for name, p in model.clipmodel.named_parameters():
        assert p.grad is None, f"Frozen CLIP parameter {name} received gradient!"
    allow = set(model.adapter_parameter_names())
    for name, p in model.named_parameters():
        if name in allow and p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"

    ckpt_p = tmp_path / "v90_visa_probe.pth"
    payload = _make_v9_payload(model, arm_cfg)
    torch.save(payload, ckpt_p)
    with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
        reloaded, _ = load_model_from_checkpoint(ckpt_p, target_dataset="MVTec", device="cpu")
    model.eval()
    reloaded.eval()
    reloaded.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=[batch["class_name"][0]])
    probe_img = batch["image"][:1]
    probe_cls = [batch["class_name"][0]]
    with torch.no_grad():
        s_orig, d_orig = model.forward_predict(probe_img, dataset_name="VisA", class_names=probe_cls, test_mode=True)
        s_rel, d_rel = reloaded.forward_predict(probe_img, dataset_name="VisA", class_names=probe_cls, test_mode=True)
    assert float((s_orig - s_rel).abs().max().item()) < 1e-6
    assert float((d_orig - d_rel).abs().max().item()) < 1e-6
