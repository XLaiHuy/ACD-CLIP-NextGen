"""Verification suite for v9.1-DualOrthoUnit (Tikhonov dual unit-axis, threshold-centered & per-stage calib, strict=True v8.3..v9.0 ckpts, 5-step VisA)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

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
from src.config import CLIP_SHA256, IMG_SIZE, PARAM_REDUCTION_MIN_X, PRIMARY_SEED, seed_everything
from src.data import RandomGrayscaleTransform, ZSADSourceTrainDataset
from src.evaluate import load_model_from_checkpoint
from src.model import SparseSubProtoCoPSACDCLIP, UnitAxisSegLogitCalibrator
from src.modules import (
    ScaleAdaptiveDualKernelDecoder,
    ZeroOriginFamilySafeAnchor,
    dustbin_cleaned_dual_gem_det_logits,
    logit_calibrated_normal_peak_loss,
    region_balanced_logit_bce_37,
)
from src.train import (
    CHECKPOINT_SCHEMA_VERSION,
    _seed_dataloader_worker,
    build_optimizer,
    compute_segmentation_loss,
    set_soft_prompt_trainable,
    train_one_step,
    validate_resume_contract,
)


@pytest.fixture(scope="module")
def clip_bundle():
    seed_everything(PRIMARY_SEED, num_threads=2)
    return load_frozen_clip(img_size=IMG_SIZE, device="cpu")


def _v91_arm_cfg() -> dict:
    """Frozen canonical v9.1-DualOrthoUnit A5_full config for historical regression parity."""
    return {
        "text_mode": "internal_lora_softprompt",
        "use_vv_seg": False,
        "vv_mode": "hybrid19",
        "image_levels": [8, 16, 24],
        "text_levels": [8, 10, 12],
        "keep_ratios": (1.0, 1.0),
        "pruning_layers": None,
        "decoder_mode": "stationary_multiscale",
        "blur_in_train": True,
        "prob_space_smoothing": False,
        "decoder_bounded_gates": False,
        "decoder_mid_kernel": 5,
        "decoder_mid_sigma": 0.9,
        "unit_axis_seg_head": True,
        "ortho_seg_diff": True,
        "use_seg_prior_bias": False,
        "unit_axis_eps_delta": 0.15,
        "seg_calib_init_scale": 10.0,
        "seg_calib_init_bias": (0.25, 0.25, 0.35),
        "seg_calib_max_scale": 20.0,
        "seg_calib_min_bias": -0.30,
        "seg_calib_max_bias": 0.75,
        "seg_calib_threshold_centered": True,
        "calib_lr": 3e-3,
        "unit_axis_det_head": True,
        "ortho_det_diff": True,
        "det_calib_init_scale": 4.5,
        "det_calib_init_bias": 0.0,
        "det_calib_max_scale": 10.0,
        "det_calib_min_bias": -3.0,
        "det_calib_max_bias": 3.0,
        "det_gem_beta_max": 0.50,
        "det_gem_beta_shift": 1.5,
        "det_label_smoothing": 0.05,
        "propagate_merged_bg": True,
        "n_bg_clusters": 4,
        "bg_cluster_mode": "spherical_kmeans",
        "t0_mode": "clip_proj",
        "text_anchor_mode": "carrier_diff",
        "text_anchor_hinge_diff": True,
        "text_cone_margin": 0.78,
        "text_gram_weight": 0.50,
        "text_stage_uniform": True,
        "hybrid_alpha_max": 0.10,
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
        "center_qk_keys": True,
        "norm_before_dfg_fusion": True,
        "dw_lora_rank": 16,
        "dw_lora_alpha": 1.0,
        "dw_trust_mu": 2.5,
        "dw_max_w": 0.35,
        "smooth_dw_gate": True,
        "dw_use_silu": False,
        "dw_use_bias": False,
        "dw_use_id": False,
        "head_nl_negative_slope": 0.1,
        "stage_ln_clip_last_only": False,
        "post_ln_head_mode": False,
        "seg_stage2_post_ln": False,
        "seg_gamma_w0_inits": (0.05, 0.05, 0.35),
        "det_gamma_w0_inits": (0.05, 0.05, 0.35),
        "seg_gamma_w0_mins": (0.05, 0.05, 0.25),
        "det_gamma_w0_mins": (0.05, 0.05, 0.25),
        "seg_gamma_w0_maxs": (0.05, 0.05, 0.50),
        "det_gamma_w0_maxs": (0.05, 0.05, 0.50),
        "nl_gate_max": 0.45,
        "attn_dim": 64,
        "scan_dim": 32,
        "key_rank": 32,
        "attn_tau": 1.20,
        "text_adapt_weight": 0.20,
        "text_trust_mu": 2.5,
        "text_max_w": 0.35,
        "use_tta_distill": False,
        "use_hpa_dsr": False,
        "hpa_dsr_lambda": 0.05,
        "use_inter_pmax": False,
        "inter_pmax_lambda": 0.25,
        "include_grayscale": False,
        "use_pos_only_dice": True,
        "use_squared_dice": False,
        "hybrid_squared_fg_dice": True,
        "lambda_bal_bce": 0.25,
        "lambda_stage_seg": 0.25,
        "lambda_stage_det": 0.20,
        "use_logit_norm_cap": True,
        "logit_norm_cap_lambda": 0.35,
        "logit_norm_cap_norm_cap": -3.5,
        "logit_norm_cap_margin_cap": 6.0,
        "logit_norm_cap_norm_weight": 0.20,
        "logit_norm_cap_inter_margin": 3.0,
        "logit_norm_cap_zero_offset": True,
        "logit_norm_cap_intra_auc": 0.15,
        "anchor_mode": "epoch3",
        "anchor_lambda": 0.002,
        "anchor_lora_a": True,
        "anchor_text_and_qk": True,
        "lr_gamma": 0.85,
        "weight_decay": 1e-4,
        "keep_schedule": "fixed_eval",
    }


def _build_v91_model(clip_model, tokenize, arm_cfg: dict) -> SparseSubProtoCoPSACDCLIP:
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
        seg_gamma_w0_maxs=arm_cfg["seg_gamma_w0_maxs"],
        det_gamma_w0_maxs=arm_cfg["det_gamma_w0_maxs"],
        nl_gate_max=arm_cfg["nl_gate_max"],
        text_mode=arm_cfg["text_mode"],
        text_adapt_weight=arm_cfg["text_adapt_weight"],
        text_trust_mu=arm_cfg["text_trust_mu"],
        text_max_w=arm_cfg["text_max_w"],
        text_anchor_mode=arm_cfg["text_anchor_mode"],
        text_anchor_hinge_diff=arm_cfg["text_anchor_hinge_diff"],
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
        center_qk_keys=arm_cfg["center_qk_keys"],
        norm_before_dfg_fusion=arm_cfg["norm_before_dfg_fusion"],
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
        unit_axis_eps_delta=arm_cfg["unit_axis_eps_delta"],
        seg_calib_init_scale=arm_cfg["seg_calib_init_scale"],
        seg_calib_init_bias=arm_cfg["seg_calib_init_bias"],
        seg_calib_max_scale=arm_cfg["seg_calib_max_scale"],
        seg_calib_min_bias=arm_cfg["seg_calib_min_bias"],
        seg_calib_max_bias=arm_cfg["seg_calib_max_bias"],
        seg_calib_threshold_centered=arm_cfg["seg_calib_threshold_centered"],
        unit_axis_det_head=arm_cfg["unit_axis_det_head"],
        ortho_det_diff=arm_cfg["ortho_det_diff"],
        det_calib_init_scale=arm_cfg["det_calib_init_scale"],
        det_calib_init_bias=arm_cfg["det_calib_init_bias"],
        det_calib_max_scale=arm_cfg["det_calib_max_scale"],
        det_calib_min_bias=arm_cfg["det_calib_min_bias"],
        det_calib_max_bias=arm_cfg["det_calib_max_bias"],
        det_gem_beta_max=arm_cfg["det_gem_beta_max"],
        det_gem_beta_shift=arm_cfg["det_gem_beta_shift"],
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


def _make_v91_payload(model: SparseSubProtoCoPSACDCLIP, arm_cfg: dict, *, arm_name: str = "A5_full") -> dict:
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
        "code_sha256": "deadbeef_v91",
        "manifest_sha256": "cafebabe_v91",
        "keep_schedule": arm_cfg["keep_schedule"],
        "use_tta_distill": bool(arm_cfg["use_tta_distill"]),
        "tta_start_epoch": 11,
        "use_hpa_dsr": bool(arm_cfg["use_hpa_dsr"]),
        "use_inter_pmax": bool(arm_cfg["use_inter_pmax"]),
        "inter_pmax_lambda": float(arm_cfg["inter_pmax_lambda"]),
        "lambda_text_anchor": float(arm_cfg.get("lambda_text_anchor", 0.20)),
        "anchor_mode": str(arm_cfg["anchor_mode"]),
        "amp": True,
        "amp_dtype": "bf16",
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
        **arch_cfg,
        "backbone_sha256": CLIP_SHA256,
        "state_dict": model.adapter_state_dict(),
    }


def test_v91_tikhonov_dual_unit_axis_stability_and_carrier_invariance(clip_bundle):
    """1. Tikhonov-damped (delta=0.15) Gram-Schmidt Unit-Axis seg & det: zero carrier leakage & finite Jacobian as ||diff||->0."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v91_arm_cfg()
    model = _build_v91_model(cm, tok, arm_cfg).train()

    seg_tok = F.normalize(torch.randn(2, 16, 768), dim=-1)
    det_tok = F.normalize(torch.randn(2, 16, 768), dim=-1)
    t0_bar = F.normalize(torch.randn(2, 768), dim=-1)
    raw_dir = torch.randn(2, 768)
    perp_dir = F.normalize(raw_dir - (raw_dir * t0_bar).sum(dim=-1, keepdim=True) * t0_bar, dim=-1)
    t_norm = F.normalize(torch.randn(2, 768), dim=-1)
    sink_mask = torch.zeros(2, 16, dtype=torch.bool)
    raw_p = torch.zeros(())
    raw_beta = torch.zeros(())

    for use_bf16 in (False, True):
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        atol = 2e-2 if use_bf16 else 1e-5

        # Inject strong carrier component along t0_bar -> exact Gram-Schmidt removal on BOTH seg & det
        t_anom_clean = t_norm + 0.45 * perp_dir
        t_anom_leaky = t_norm + 0.45 * perp_dir + 3.5 * t0_bar
        fused_clean = torch.stack([t_norm, t_anom_clean], dim=-1)
        fused_leaky = torch.stack([t_norm, t_anom_leaky], dim=-1)

        with torch.amp.autocast("cpu", dtype=dtype, enabled=use_bf16):
            s_clean = model.compute_stage_seg_logits(0, seg_tok.to(dtype), fused_clean.to(dtype), t0_bar=t0_bar.to(dtype))
            s_leaky = model.compute_stage_seg_logits(0, seg_tok.to(dtype), fused_leaky.to(dtype), t0_bar=t0_bar.to(dtype))
            s_det, b_det = model.det_logit_calib.scale_and_bias(0)
            d_clean = dustbin_cleaned_dual_gem_det_logits(
                det_tok.to(dtype), fused_clean.to(dtype), sink_mask, None, 2.5, raw_p, raw_beta,
                grid_side=4, unit_axis=True, ortho_diff=True, t0_bar=t0_bar.to(dtype),
                unit_axis_eps_delta=0.15, logit_scale_t=s_det, logit_bias_t=b_det,
                gem_beta_max=0.50, gem_beta_shift=1.5,
            )
            d_leaky = dustbin_cleaned_dual_gem_det_logits(
                det_tok.to(dtype), fused_leaky.to(dtype), sink_mask, None, 2.5, raw_p, raw_beta,
                grid_side=4, unit_axis=True, ortho_diff=True, t0_bar=t0_bar.to(dtype),
                unit_axis_eps_delta=0.15, logit_scale_t=s_det, logit_bias_t=b_det,
                gem_beta_max=0.50, gem_beta_shift=1.5,
            )
        assert torch.allclose(s_clean, s_leaky, atol=atol)
        assert torch.allclose(d_clean, d_leaky, atol=atol)

        # Near-zero diff ||diff_perp|| = 1e-4 must NOT blow up gradient thanks to Tikhonov delta=0.15
        tb_u = F.normalize(t0_bar.to(dtype).float(), dim=-1)
        tiny_diff = (1e-4 * perp_dir + 0.8 * tb_u).clone().detach().requires_grad_(True)
        fused_tiny = torch.stack([t_norm.detach(), t_norm.detach() + tiny_diff], dim=-1)
        with torch.amp.autocast("cpu", dtype=dtype, enabled=use_bf16):
            ls = model.compute_stage_seg_logits(0, seg_tok.to(dtype), fused_tiny, t0_bar=tb_u)
            s_det, b_det = model.det_logit_calib.scale_and_bias(0)
            ld = dustbin_cleaned_dual_gem_det_logits(
                det_tok.to(dtype), fused_tiny, sink_mask, None, 2.5, raw_p, raw_beta,
                grid_side=4, unit_axis=True, ortho_diff=True, t0_bar=tb_u,
                unit_axis_eps_delta=0.15, logit_scale_t=s_det, logit_bias_t=b_det,
                gem_beta_max=0.50, gem_beta_shift=1.5,
            )
        (ls[..., 1].sum() + ld[:, 1].sum()).backward()
        g = tiny_diff.grad.float()
        assert torch.isfinite(g).all()
        assert float(g.norm().item()) < 500.0, f"Tikhonov damping failed to bound Jacobian at tiny diff: {g.norm().item()}"
        carrier_grad = (g * tb_u).sum(dim=-1).abs().max().item()
        assert carrier_grad < 1e-4, f"Non-zero carrier grad along t0_bar: {carrier_grad}"


def test_v91_threshold_centered_and_per_stage_supervision_breaks_lockstep(clip_bundle):
    """2. Threshold-centered seg_logit_calib + per-stage supervision breaks lockstep bias across stages."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cal = UnitAxisSegLogitCalibrator(
        n_groups=3, init_scale=10.0, init_bias=(0.25, 0.25, 0.35),
        max_scale=20.0, min_bias=-0.30, max_bias=0.75, threshold_centered=True,
    )
    assert abs(float(cal.scale_and_bias(0)[1].item()) - 0.25) < 1e-6
    assert abs(float(cal.scale_and_bias(2)[1].item()) - 0.35) < 1e-6

    cm, tok = clip_bundle
    arm_cfg = _v91_arm_cfg()
    # Start all 3 seg thresholds from identical bias [0.25, 0.25, 0.25] & det biases [0, 0, 0]
    cfg_eq = {**arm_cfg, "seg_calib_init_bias": (0.25, 0.25, 0.25), "det_calib_init_bias": 0.0}
    model = _build_v91_model(cm, tok, cfg_eq).train()
    opt = build_optimizer(
        model, lr=1e-3, text_lr=1.5e-4, soft_prompt_lr=5e-5,
        calib_lr=arm_cfg["calib_lr"], weight_decay=arm_cfg["weight_decay"],
    )
    batch = {
        "image": torch.randn(2, 3, IMG_SIZE, IMG_SIZE),
        "mask": torch.zeros(2, 1, IMG_SIZE, IMG_SIZE),
        "label": torch.tensor([0, 1], dtype=torch.long),
        "class_name": ["candle", "pcb1"],
    }
    batch["mask"][1, 0, 180:260, 180:260] = 1.0

    for _ in range(2):
        stats = train_one_step(
            model, batch, "VisA", opt, anchor=None,
            use_tta_distill=False,
            use_hpa_dsr=False, use_inter_pmax=False,
            use_pos_only_dice=True, use_squared_dice=False,
            hybrid_squared_fg_dice=True,
            lambda_bal_bce=0.25, lambda_stage_seg=0.25, lambda_stage_det=0.20,
            use_logit_norm_cap=True, logit_norm_cap_lambda=0.35,
            logit_norm_cap_norm_cap=-3.5, logit_norm_cap_margin_cap=6.0,
            logit_norm_cap_norm_weight=0.20, logit_norm_cap_inter_margin=3.0,
            logit_norm_cap_zero_offset=True, logit_norm_cap_intra_auc=0.15,
            det_label_smoothing=0.05,
        )
        assert not stats["skipped_nonfinite"]

    sb = model.seg_logit_calib.bias.detach().tolist()
    db = model.det_logit_calib.bias.detach().tolist()
    sg = model.seg_logit_calib.bias.grad.detach().tolist()
    dg = model.det_logit_calib.bias.grad.detach().tolist()
    assert abs(sg[0] - sg[1]) > 1e-5 and abs(sg[1] - sg[2]) > 1e-5, f"Per-stage seg bias grad still lockstep: {sg}"
    assert abs(dg[0] - dg[1]) > 1e-5 and abs(dg[1] - dg[2]) > 1e-5, f"Per-stage det bias grad still lockstep: {dg}"
    assert max(abs(sb[0] - sb[1]), abs(sb[1] - sb[2])) > 1e-5, f"Per-stage seg bias still lockstep: {sb}"
    assert max(abs(db[0] - db[1]), abs(db[1] - db[2])) > 0.0, f"Per-stage det bias still lockstep: {db}"


def test_v91_center_qk_keys_and_norm_before_dfg_fusion_grads(clip_bundle):
    """3. center_qk_keys prevents [-1,-1,-1] antiparallel key collapse & norm_before_dfg_fusion preserves Q/K/DCS grads."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v91_arm_cfg()
    model = _build_v91_model(cm, tok, arm_cfg).train()
    model.attn_gateway.set_dfg_beta(0.10)

    imgs = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    t0_b = torch.randn(2, 3, 768, 2)
    # Check key centering directly on synthetic collinear inputs
    gw = model.attn_gateway
    assert gw.center_qk_keys is True
    with torch.no_grad():
        for g_idx in range(3):
            # Force Stage-2 key projection to output identical aligned vectors across stages before centering
            gw.vision_text_k[g_idx].k_up.weight.fill_(0.05)
            gw.vision_text_k[g_idx].k_down.weight.fill_(0.05)
    t_feat = torch.randn(2, 3, 768, 2)
    seg_tok = F.normalize(torch.randn(2, 16, 768), dim=-1)
    fused, st = gw.forward_stage(2, seg_tok, t_feat)
    assert float(st["w_stage"].max().item()) < 0.85, f"w_stage should stay balanced under centered keys: {st['w_stage']}"

    # Verify non-zero grads flow through norm_before_dfg_fusion into Q, K, and DCS branches!
    model.zero_grad(set_to_none=True)
    out = model.forward_predict(imgs, dataset_name="VisA", class_names=["candle", "pcb1"], return_aux=True)
    loss = out["seg_out"][:, 1].mean()
    loss.backward()
    q_grads = [float(p.grad.abs().max().item()) for p in model.attn_gateway.vision_text_q.parameters() if p.grad is not None]
    k_grads = [float(p.grad.abs().max().item()) for p in model.attn_gateway.vision_text_k.parameters() if p.grad is not None]
    dcs_grads = [float(p.grad.abs().max().item()) for p in model.attn_gateway.dcs_branches.parameters() if p.grad is not None]
    assert q_grads and max(q_grads) > 0.0
    assert k_grads and max(k_grads) > 0.0
    assert dcs_grads and max(dcs_grads) > 0.0


def test_v91_zero_offset_loss_band_balanced_bce_hybrid_dice_and_no_grayscale():
    """4. Zero-offset logit_norm_cap clean band [-6.0, -3.5], region_balanced_logit_bce_37, hybrid dice, no RandomGrayscale."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    # In [-6.0, -3.5], normal margin -4.0 must produce EXACT ZERO normal/mcap loss
    logits_clean = torch.zeros(2, 2, 37, 37)
    logits_clean[0, 1] = -2.0; logits_clean[0, 0] = 2.0  # margin = -4.0 in [-6.0, -3.5]
    logits_clean[1, 1] = -2.0; logits_clean[1, 0] = 2.0
    logits_clean[1, 1, 10:15, 10:15] = 2.5; logits_clean[1, 0, 10:15, 10:15] = -2.5  # anom margin = +5.0 (fg-max_n = +9.0)
    mask = torch.zeros(2, 1, IMG_SIZE, IMG_SIZE)
    mask[1, 0, 140:210, 140:210] = 1.0
    labels = torch.tensor([0, 1], dtype=torch.long)

    l_zero = logit_calibrated_normal_peak_loss(
        logits_clean, mask, labels,
        norm_cap=-3.5, margin_cap=6.0, inter_margin=3.0,
        norm_weight=0.20, zero_offset_peak=True, intra_auc_weight=0.15,
    )
    assert float(l_zero.item()) < 0.05, f"Expected near-zero loss in clean [-6.0, -3.5] band, got {l_zero.item()}"

    # Legacy logsumexp at -4.0 would fire false penalty due to +1.805 entropy offset
    l_bce = region_balanced_logit_bce_37(logits_clean, mask)
    assert torch.isfinite(l_bce) and float(l_bce.item()) > 0.0

    # Micro-defect fallback in region_balanced_logit_bce_37 (1 pixel inside cell -> avg_pool < 0.25)
    micro_mask = torch.zeros(1, 1, IMG_SIZE, IMG_SIZE)
    micro_mask[0, 0, 100, 100] = 1.0
    micro_logits = torch.zeros(1, 2, 37, 37, requires_grad=True)
    l_micro = region_balanced_logit_bce_37(micro_logits, micro_mask)
    l_micro.backward()
    assert float(micro_logits.grad.abs().max().item()) > 0.0

    # Hybrid squared FG dice finite & differentiable
    probs = F.softmax(logits_clean, dim=1)
    probs_up = F.interpolate(probs, size=mask.shape[-2:], mode="bilinear", align_corners=False)
    l_hyb = compute_segmentation_loss(probs_up, mask, use_pos_only_dice=True, use_squared_dice=False, hybrid_squared_fg_dice=True)
    assert torch.isfinite(l_hyb)

    # Default ZSADSourceTrainDataset excludes RandomGrayscaleTransform
    ds_no_gray = ZSADSourceTrainDataset("VisA", img_size=IMG_SIZE, phys_aug_prob=0.25)
    choices_default = ds_no_gray.physics_aug.transforms[0].transforms
    assert not any(isinstance(t, RandomGrayscaleTransform) for t in choices_default)
    assert not any(isinstance(t, RandomGrayscaleTransform) for t in ds_no_gray.transform_x.transforms)
    ds_with_gray = ZSADSourceTrainDataset("VisA", img_size=IMG_SIZE, phys_aug_prob=0.25, include_grayscale=True)
    assert any(isinstance(t, RandomGrayscaleTransform) for t in ds_with_gray.transform_x.transforms)


def test_v91_param_budget_zero_dead_zero_eval_text_calls_and_clip_buckets(clip_bundle):
    """5. Canonical v9.1 == 1,856,483 params (<=2.22M), 0 dead params, 0 eval text calls, separate calib_clip & det_calib_clip."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v91_arm_cfg()
    model = _build_v91_model(cm, tok, arm_cfg)
    bd = model.parameter_breakdown()
    assert bd["total_trainable"] == 1_856_483, f"Expected 1,856,483 v9.1 params, got {bd}"
    assert bd["active_requires_grad"] == 1_856_483
    assert bd["total_trainable"] <= 11_110_000 / PARAM_REDUCTION_MIN_X
    assert model.get_architecture_config()["arch_version"] == "v9.1-DualOrthoUnit"

    # Separate calib_no_decay, calib_clip, and det_calib_clip buckets + 0 dead params after 2 steps
    model.train()
    model.internal_text.set_hybrid_alpha(arm_cfg["hybrid_alpha_max"])
    model.attn_gateway.set_dfg_beta(0.10)
    opt = build_optimizer(
        model, lr=1e-3, text_lr=1.5e-4, soft_prompt_lr=5e-5,
        calib_lr=arm_cfg["calib_lr"], weight_decay=arm_cfg["weight_decay"],
    )
    set_soft_prompt_trainable(model, opt, True)
    calib_groups = [g for g in opt.param_groups if g.get("name") == "calib_no_decay"]
    assert len(calib_groups) == 1 and abs(calib_groups[0]["lr"] - 3e-3) < 1e-8
    assert len(calib_groups[0]["params"]) == 4

    seg_calib_ids = {id(p) for n, p in model.named_parameters() if n.startswith("seg_logit_calib.")}
    det_calib_ids = {id(p) for n, p in model.named_parameters() if n.startswith("det_logit_calib.")}
    seen_buckets: list[set[int]] = []
    orig_clip = nn.utils.clip_grad_norm_

    def _spy_clip(params, max_norm, *args, **kwargs):
        p_list = list(params)
        seen_buckets.append({id(p) for p in p_list})
        return orig_clip(p_list, max_norm, *args, **kwargs)

    batch = {
        "image": torch.randn(2, 3, IMG_SIZE, IMG_SIZE),
        "mask": torch.zeros(2, 1, IMG_SIZE, IMG_SIZE),
        "label": torch.tensor([0, 1], dtype=torch.long),
        "class_name": ["candle", "pcb1"],
    }
    batch["mask"][1, 0, 200:230, 200:230] = 1.0

    with patch("src.train.nn.utils.clip_grad_norm_", side_effect=_spy_clip):
        s1 = train_one_step(
            model, batch, "VisA", opt, anchor=None, use_tta_distill=False,
            use_hpa_dsr=False, use_inter_pmax=False,
            use_pos_only_dice=True, use_squared_dice=False, hybrid_squared_fg_dice=True,
            lambda_bal_bce=0.25, lambda_stage_seg=0.25, lambda_stage_det=0.20,
            use_logit_norm_cap=True, logit_norm_cap_lambda=0.35,
            logit_norm_cap_norm_cap=-3.5, logit_norm_cap_margin_cap=6.0,
            logit_norm_cap_norm_weight=0.20, logit_norm_cap_inter_margin=3.0,
            logit_norm_cap_zero_offset=True, logit_norm_cap_intra_auc=0.15,
            det_label_smoothing=0.05,
        )
    s2 = train_one_step(
        model, batch, "VisA", opt, anchor=None, use_tta_distill=False,
        use_hpa_dsr=False, use_inter_pmax=False,
        use_pos_only_dice=True, use_squared_dice=False, hybrid_squared_fg_dice=True,
        lambda_bal_bce=0.25, lambda_stage_seg=0.25, lambda_stage_det=0.20,
        use_logit_norm_cap=True, logit_norm_cap_lambda=0.35,
        logit_norm_cap_norm_cap=-3.5, logit_norm_cap_margin_cap=6.0,
        logit_norm_cap_norm_weight=0.20, logit_norm_cap_inter_margin=3.0,
        logit_norm_cap_zero_offset=True, logit_norm_cap_intra_auc=0.15,
        det_label_smoothing=0.05,
    )
    assert not s1["skipped_nonfinite"] and not s2["skipped_nonfinite"]
    assert [b for b in seen_buckets if b & seg_calib_ids] == [seg_calib_ids]
    assert [b for b in seen_buckets if b & det_calib_ids] == [det_calib_ids]

    allow = set(model.adapter_parameter_names())
    dead_grads = [
        n for n, p in sorted(model.named_parameters()) if n in allow and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)
    ]
    zero_norms = [
        n for n, p in sorted(model.named_parameters()) if n in allow and float(p.detach().float().norm().item()) == 0.0
    ]
    assert not dead_grads, f"Dead gradients: {dead_grads}"
    assert not zero_norms, f"Zero-norm params: {zero_norms}"

    # 0 eval Text Encoder calls + folded eval parity < 1e-5
    model.eval()
    calls = {"resblock0": 0, "tok_emb": 0}
    hk1 = cm.transformer.resblocks[0].register_forward_hook(lambda _m, _i, _o: calls.__setitem__("resblock0", calls["resblock0"] + 1))
    hk2 = cm.token_embedding.register_forward_hook(lambda _m, _i, _o: calls.__setitem__("tok_emb", calls["tok_emb"] + 1))
    try:
        imgs = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        model.set_folded_eval(False)
        model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle", "pcb1"])
        calls["resblock0"] = 0; calls["tok_emb"] = 0
        with torch.no_grad():
            su, du = model.forward_predict(imgs, dataset_name="VisA", class_names=["candle", "pcb1"], test_mode=True)
        assert calls["resblock0"] == 0 and calls["tok_emb"] == 0

        model.set_folded_eval(True)
        model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle", "pcb1"])
        calls["resblock0"] = 0; calls["tok_emb"] = 0
        with torch.no_grad():
            sf, df = model.forward_predict(imgs, dataset_name="VisA", class_names=["candle", "pcb1"], test_mode=True)
        assert calls["resblock0"] == 0 and calls["tok_emb"] == 0
        assert float((su - sf).abs().max().item()) < 1e-5
        assert float((du - df).abs().max().item()) < 1e-5
    finally:
        hk1.remove(); hk2.remove()


def test_v91_strict_load_all_five_historical_ckpts_roundtrip_and_cuda_gate(clip_bundle, tmp_path: Path):
    """6. strict=True loads v8.3..v9.0 checkpoints + v9.1 roundtrip, validate_resume_contract & cmd_cuda_gate."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    expected = [
        ("outputs/stage2_v8_3_rootfixed/adapter_e12.pth", 2_143_327),
        ("outputs/stage2_v8_4_tier2/adapter_e12.pth", 2_143_327),
        ("outputs/stage2_v8_4b_dualvv/adapter_e15.pth", 1_839_954),
        ("outputs/stage2_v8_5_hybridvv/adapter_e12.pth", 1_856_480),
        ("outputs/stage2_v9_0_orthounit/adapter_e12.pth", 1_856_481),
    ]
    for rel_path, expected_params in expected:
        ckpt_path = NEXTGEN_ROOT / rel_path
        assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
        with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
            loaded, _ = load_model_from_checkpoint(ckpt_path, target_dataset="BTAD", device="cpu")
        assert loaded.parameter_breakdown()["total_trainable"] == expected_params

    # v9.1 save/load roundtrip
    arm_cfg = _v91_arm_cfg()
    model = _build_v91_model(cm, tok, arm_cfg).eval()
    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
    payload = _make_v91_payload(model, arm_cfg)
    ckpt_p = tmp_path / "v91_roundtrip.pth"
    torch.save(payload, ckpt_p)
    with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
        reloaded, _ = load_model_from_checkpoint(ckpt_p, target_dataset="MVTec", device="cpu")
    assert reloaded.get_architecture_config()["arch_version"] == "v9.1-DualOrthoUnit"
    assert reloaded.parameter_breakdown()["total_trainable"] == 1_856_483
    x_test = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    reloaded.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
    with torch.no_grad():
        s0, d0 = model.forward_predict(x_test, dataset_name="VisA", class_names=["candle"], test_mode=True)
        s1, d1 = reloaded.forward_predict(x_test, dataset_name="VisA", class_names=["candle"], test_mode=True)
    assert float((s0 - s1).abs().max().item()) < 1e-6
    assert float((d0 - d1).abs().max().item()) < 1e-6

    # validate_resume_contract parity + rejection
    arch_cfg = model.get_architecture_config()
    arch_cfg["keep_ratios_eval"] = list(arm_cfg["keep_ratios"])
    validate_resume_contract(
        payload, dataset="VisA", seed=PRIMARY_SEED, arm_name="A5_full",
        code_sha="deadbeef_v91", manifest_sha="cafebabe_v91", arch_cfg=arch_cfg,
        keep_schedule=arm_cfg["keep_schedule"], use_amp=True, amp_dtype="bf16",
        use_tta_distill=False, tta_start_epoch=11, use_hpa_dsr=False,
        use_inter_pmax=False, inter_pmax_lambda=0.25, lambda_text_anchor=0.20, anchor_mode="epoch3",
    )
    for bad_key, bad_val in (
        ("unit_axis_det_head", False),
        ("center_qk_keys", False),
        ("seg_calib_threshold_centered", False),
        ("unit_axis_eps_delta", 0.0),
        ("seg_gamma_w0_maxs", [0.05, 0.05, 0.60]),
    ):
        bad_payload = dict(payload)
        bad_payload[bad_key] = bad_val
        with pytest.raises(ValueError, match=bad_key):
            validate_resume_contract(
                bad_payload, dataset="VisA", seed=PRIMARY_SEED, arm_name="A5_full",
                code_sha="deadbeef_v91", manifest_sha="cafebabe_v91", arch_cfg=arch_cfg,
                keep_schedule=arm_cfg["keep_schedule"], use_amp=True, amp_dtype="bf16",
                use_tta_distill=False, tta_start_epoch=11, use_hpa_dsr=False,
                use_inter_pmax=False, inter_pmax_lambda=0.25, lambda_text_anchor=0.20, anchor_mode="epoch3",
            )

    # cmd_cuda_gate forwards v9.1 kwargs cleanly
    class _FakeA15(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4))
        def parameters(self, recurse=True):
            return [self.w]
        def forward(self, x):
            return [torch.ones(x.shape[0], 4, 768)] * 3, [torch.ones(x.shape[0], 4, 768)] * 3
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
        arm_name="A5_full", batch_sizes=[4], warmup=1, iters=1, runs_path=tmp_path / "gate_v91.jsonl"
    )
    with patch.object(
        run_mod, "parse_arm_model_kwargs", return_value=arm_cfg,
    ), patch.object(
        run_mod, "_build_ref_baseline_model",
        side_effect=lambda *a, **k: (_FakeA15(), lambda m, ds, dev: {"candle": torch.ones(3, 768, 2)}),
    ), patch.object(
        run_mod, "load_frozen_clip", return_value=(nn.Identity(), lambda s: s),
    ), patch.object(
        run_mod, "SparseSubProtoCoPSACDCLIP", side_effect=lambda c_m, **kw: _FakeCand(c_m, **kw),
    ), patch.object(
        run_mod, "get_stratified_minibatch", return_value=fake_batch,
    ):
        rc = run_mod.cmd_cuda_gate(gate_args)
    assert rc == 2
    assert _FakeCand.captured["unit_axis_det_head"] is True
    assert _FakeCand.captured["ortho_det_diff"] is True
    assert _FakeCand.captured["center_qk_keys"] is True
    assert _FakeCand.captured["norm_before_dfg_fusion"] is True
    assert _FakeCand.captured["seg_calib_threshold_centered"] is True
    assert _FakeCand.captured["unit_axis_eps_delta"] == 0.15
    assert _FakeCand.captured["seg_gamma_w0_maxs"] == arm_cfg["seg_gamma_w0_maxs"]
    assert _FakeCand.captured["det_gamma_w0_maxs"] == arm_cfg["det_gamma_w0_maxs"]


def test_v91_five_step_real_visa_cpu_probe_and_ckpt_parity(clip_bundle, tmp_path: Path):
    """7. 5-step real-VisA CPU probe: finite, distinct seg & det biases, det_loss moves cleanly, anchor<=0.10, 0 CLIP grads."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v91_arm_cfg()
    model = _build_v91_model(cm, tok, arm_cfg).train()
    model.precache_dataset_prototypes("VisA", torch.device("cpu"))

    optimizer = build_optimizer(
        model, lr=1e-3, text_lr=1.5e-4, soft_prompt_lr=5e-5,
        calib_lr=arm_cfg["calib_lr"], weight_decay=arm_cfg["weight_decay"],
    )
    anchor = ZeroOriginFamilySafeAnchor(model, rho=0.10)

    dl_gen = torch.Generator()
    dl_gen.manual_seed(PRIMARY_SEED)
    train_ds = ZSADSourceTrainDataset(
        "VisA", img_size=IMG_SIZE, phys_aug_prob=0.25, include_grayscale=arm_cfg["include_grayscale"]
    )
    loader = DataLoader(
        train_ds, batch_size=2, shuffle=True, num_workers=0,
        worker_init_fn=_seed_dataloader_worker, generator=dl_gen,
    )

    model.internal_text.set_hybrid_alpha(arm_cfg["hybrid_alpha_max"])
    set_soft_prompt_trainable(model, optimizer, True)
    model.attn_gateway.set_dfg_beta(0.10)

    it = iter(loader)
    step_logs: list[dict] = []
    for step_idx in range(1, 6):
        batch = next(it)
        if step_idx == 3:
            anchor.snapshot_current_as_origin(
                model, anchor_all_visual=True, epoch=3,
                anchor_lora_a=arm_cfg["anchor_lora_a"], anchor_text_and_qk=arm_cfg["anchor_text_and_qk"],
            )
        stats = train_one_step(
            model, batch, "VisA", optimizer,
            anchor=(anchor if step_idx >= 3 else None),
            anchor_lambda=arm_cfg["anchor_lambda"],
            lambda_text_anchor=0.20,
            use_tta_distill=False,
            use_hpa_dsr=False, use_inter_pmax=False,
            use_pos_only_dice=arm_cfg["use_pos_only_dice"],
            use_squared_dice=arm_cfg["use_squared_dice"],
            hybrid_squared_fg_dice=arm_cfg["hybrid_squared_fg_dice"],
            lambda_bal_bce=arm_cfg["lambda_bal_bce"],
            lambda_stage_seg=arm_cfg["lambda_stage_seg"],
            lambda_stage_det=arm_cfg["lambda_stage_det"],
            use_logit_norm_cap=arm_cfg["use_logit_norm_cap"],
            logit_norm_cap_lambda=arm_cfg["logit_norm_cap_lambda"],
            logit_norm_cap_norm_cap=arm_cfg["logit_norm_cap_norm_cap"],
            logit_norm_cap_margin_cap=arm_cfg["logit_norm_cap_margin_cap"],
            logit_norm_cap_norm_weight=arm_cfg["logit_norm_cap_norm_weight"],
            logit_norm_cap_inter_margin=arm_cfg["logit_norm_cap_inter_margin"],
            logit_norm_cap_zero_offset=arm_cfg["logit_norm_cap_zero_offset"],
            logit_norm_cap_intra_auc=arm_cfg["logit_norm_cap_intra_auc"],
            det_label_smoothing=arm_cfg["det_label_smoothing"],
        )
        assert not stats["skipped_nonfinite"], f"Step {step_idx} skipped non-finite"
        for lk in ("task_loss", "loss_seg", "loss_det", "loss_bal_bce", "loss_stage_seg", "loss_stage_det", "loss_text_anchor"):
            assert torch.isfinite(torch.tensor(stats[lk])), f"Non-finite {lk} at step {step_idx}"
        assert stats["max_effective_anchor_ratio"] <= 0.10 + 1e-6
        step_logs.append(stats)

    assert model.seg_logit_calib.log_scale.grad is not None and float(model.seg_logit_calib.log_scale.grad.abs().max().item()) > 0.0
    assert model.seg_logit_calib.bias.grad is not None and float(model.seg_logit_calib.bias.grad.abs().max().item()) > 0.0
    assert model.det_logit_calib.log_scale.grad is not None and float(model.det_logit_calib.log_scale.grad.abs().max().item()) > 0.0
    assert model.det_logit_calib.bias.grad is not None and float(model.det_logit_calib.bias.grad.abs().max().item()) > 0.0

    # Per-stage seg thresholds and det biases must not be lockstep identical
    sb = model.seg_logit_calib.bias.detach().tolist()
    db = model.det_logit_calib.bias.detach().tolist()
    sg = model.seg_logit_calib.bias.grad.detach().tolist()
    dg = model.det_logit_calib.bias.grad.detach().tolist()
    assert abs(sg[0] - sg[1]) > 1e-5 and abs(sg[1] - sg[2]) > 1e-5, f"Per-stage seg bias grad still lockstep: {sg}"
    assert abs(dg[0] - dg[1]) > 1e-5 and abs(dg[1] - dg[2]) > 1e-5, f"Per-stage det bias grad still lockstep: {dg}"
    assert max(abs(sb[0] - sb[1]), abs(sb[1] - sb[2])) > 1e-5
    assert max(abs(db[0] - db[1]), abs(db[1] - db[2])) > 0.0

    for name, p in model.clipmodel.named_parameters():
        assert p.grad is None, f"Frozen CLIP parameter {name} received gradient!"

    ckpt_p = tmp_path / "v91_visa_probe.pth"
    torch.save(_make_v91_payload(model, arm_cfg), ckpt_p)
    with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
        reloaded, _ = load_model_from_checkpoint(ckpt_p, target_dataset="MVTec", device="cpu")
    model.eval()
    reloaded.eval()
    reloaded.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=[batch["class_name"][0]])
    with torch.no_grad():
        s_orig, d_orig = model.forward_predict(batch["image"][:1], dataset_name="VisA", class_names=[batch["class_name"][0]], test_mode=True)
        s_rel, d_rel = reloaded.forward_predict(batch["image"][:1], dataset_name="VisA", class_names=[batch["class_name"][0]], test_mode=True)
    assert float((s_orig - s_rel).abs().max().item()) < 1e-6
    assert float((d_orig - d_rel).abs().max().item()) < 1e-6
