"""Verification suite for v9.2-GroundedDualOrtho (Smooth bounds, Tri-Evidence Det, BG/Spatial Losses, strict=True v8.3..v9.1 ckpts, 5-step VisA)."""

from __future__ import annotations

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

import run_benchmark as run_mod
from src.clip_backbone import load_frozen_clip
from src.config import CLIP_SHA256, IMG_SIZE, PARAM_REDUCTION_MIN_X, PRIMARY_SEED, seed_everything
from src.data import ZSADSourceTrainDataset
from src.evaluate import load_model_from_checkpoint
from src.model import SparseSubProtoCoPSACDCLIP, UnitAxisSegLogitCalibrator
from src.modules import (
    CLIPAnchoredLowRankHead,
    ScaleAdaptiveDualKernelDecoder,
    ZeroOriginFamilySafeAnchor,
    det_patch_spatial_contrast_loss,
    det_stage_margin_cap_loss,
    dustbin_cleaned_dual_gem_det_logits,
    logit_calibrated_normal_peak_loss,
    region_balanced_logit_bce_37,
)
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


def _v92_arm_cfg() -> dict:
    """Frozen canonical v9.2-GroundedDualOrtho A5_full config for historical regression parity."""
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
        "train_blur_fine_only": True,
        "unit_axis_seg_head": True,
        "ortho_seg_diff": True,
        "use_seg_prior_bias": False,
        "unit_axis_eps_delta": 0.15,
        "smooth_calib_bounds": True,
        "seg_calib_init_scale": 8.0,
        "seg_calib_init_bias": (0.35, 0.40, 0.45),
        "seg_calib_min_scale": 2.0,
        "seg_calib_max_scale": 14.0,
        "seg_calib_min_bias": -0.10,
        "seg_calib_max_bias": 0.80,
        "seg_calib_threshold_centered": True,
        "calib_lr": 1e-3,
        "unit_axis_det_head": True,
        "ortho_det_diff": True,
        "det_calib_init_scale": 4.0,
        "det_calib_init_bias": 0.05,
        "det_calib_min_scale": 1.0,
        "det_calib_max_scale": 7.5,
        "det_calib_min_bias": -0.15,
        "det_calib_max_bias": 0.30,
        "det_calib_threshold_centered": True,
        "det_gem_beta_max": 0.50,
        "det_gem_beta_shift": 1.5,
        "det_seg_attn_tau": 1.5,
        "det_gem_on_seg": True,
        "det_tri_evidence": True,
        "det_tri_weights": (0.35, 0.35, 0.30),
        "det_label_smoothing": 0.0,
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
        "det_nl_rank": 32,
        "det_nl_alpha": 32.0,
        "det_nl_act": "tanh",
        "head_nl_dropout": 0.10,
        "zero_head_ln_bias": True,
        "smooth_head_gamma_w0": True,
        "stage_ln_clip_last_only": False,
        "post_ln_head_mode": False,
        "seg_stage2_post_ln": False,
        "seg_gamma_w0_inits": (0.05, 0.05, 0.45),
        "det_gamma_w0_inits": (0.05, 0.05, 0.25),
        "seg_gamma_w0_mins": (0.05, 0.05, 0.25),
        "det_gamma_w0_mins": (0.05, 0.05, 0.05),
        "seg_gamma_w0_maxs": (0.05, 0.05, 0.85),
        "det_gamma_w0_maxs": (0.05, 0.05, 0.45),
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
        "use_inter_pmax": False,
        "inter_pmax_lambda": 0.25,
        "include_grayscale": False,
        "use_pos_only_dice": True,
        "use_squared_dice": False,
        "hybrid_squared_fg_dice": True,
        "lambda_bal_bce": 0.25,
        "bal_bce_fg_weight": 0.35,
        "bal_bce_any_fg": True,
        "lambda_stage_seg": 0.25,
        "lambda_stage_det": 0.20,
        "lambda_det_margin_cap": 0.05,
        "det_margin_cap": 5.0,
        "lambda_det_patch_contrast": 0.25,
        "use_logit_norm_cap": True,
        "logit_norm_cap_lambda": 0.35,
        "logit_norm_cap_norm_cap": -3.5,
        "logit_norm_cap_margin_cap": 6.0,
        "logit_norm_cap_norm_weight": 0.20,
        "logit_norm_cap_inter_margin": 3.0,
        "logit_norm_cap_zero_offset": True,
        "logit_norm_cap_intra_auc": 0.15,
        "logit_norm_cap_pos_margin_cap": 5.0,
        "logit_norm_cap_neg_margin_cap": 12.0,
        "logit_norm_cap_bg_pos_weight": 0.35,
        "anchor_mode": "epoch3",
        "anchor_lambda": 0.002,
        "anchor_lora_a": True,
        "anchor_text_and_qk": True,
        "anchor_keep_lora_b_zero": True,
        "anchor_calib": True,
        "hpa_dsr_lambda": 0.05,
        "lr_gamma": 0.85,
        "weight_decay": 1e-4,
        "keep_schedule": "fixed_eval",
    }


def _build_v92_model(clip_model, tokenize, arm_cfg: dict) -> SparseSubProtoCoPSACDCLIP:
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
        det_nl_rank=arm_cfg["det_nl_rank"],
        det_nl_alpha=arm_cfg["det_nl_alpha"],
        head_nl_negative_slope=arm_cfg["head_nl_negative_slope"],
        det_nl_act=arm_cfg["det_nl_act"],
        head_nl_dropout=arm_cfg["head_nl_dropout"],
        zero_head_ln_bias=arm_cfg["zero_head_ln_bias"],
        smooth_head_gamma_w0=arm_cfg["smooth_head_gamma_w0"],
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
        train_blur_fine_only=arm_cfg["train_blur_fine_only"],
        unit_axis_seg_head=arm_cfg["unit_axis_seg_head"],
        ortho_seg_diff=arm_cfg["ortho_seg_diff"],
        use_seg_prior_bias=arm_cfg["use_seg_prior_bias"],
        unit_axis_eps_delta=arm_cfg["unit_axis_eps_delta"],
        smooth_calib_bounds=arm_cfg["smooth_calib_bounds"],
        seg_calib_init_scale=arm_cfg["seg_calib_init_scale"],
        seg_calib_init_bias=arm_cfg["seg_calib_init_bias"],
        seg_calib_min_scale=arm_cfg["seg_calib_min_scale"],
        seg_calib_max_scale=arm_cfg["seg_calib_max_scale"],
        seg_calib_min_bias=arm_cfg["seg_calib_min_bias"],
        seg_calib_max_bias=arm_cfg["seg_calib_max_bias"],
        seg_calib_threshold_centered=arm_cfg["seg_calib_threshold_centered"],
        unit_axis_det_head=arm_cfg["unit_axis_det_head"],
        ortho_det_diff=arm_cfg["ortho_det_diff"],
        det_calib_init_scale=arm_cfg["det_calib_init_scale"],
        det_calib_init_bias=arm_cfg["det_calib_init_bias"],
        det_calib_min_scale=arm_cfg["det_calib_min_scale"],
        det_calib_max_scale=arm_cfg["det_calib_max_scale"],
        det_calib_min_bias=arm_cfg["det_calib_min_bias"],
        det_calib_max_bias=arm_cfg["det_calib_max_bias"],
        det_calib_threshold_centered=arm_cfg["det_calib_threshold_centered"],
        det_gem_beta_max=arm_cfg["det_gem_beta_max"],
        det_gem_beta_shift=arm_cfg["det_gem_beta_shift"],
        det_seg_attn_tau=arm_cfg["det_seg_attn_tau"],
        det_gem_on_seg=arm_cfg["det_gem_on_seg"],
        det_tri_evidence=arm_cfg["det_tri_evidence"],
        det_tri_weights=arm_cfg["det_tri_weights"],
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


def _make_v92_payload(model: SparseSubProtoCoPSACDCLIP, arm_cfg: dict, *, arm_name: str = "A5_full") -> dict:
    arch_cfg = model.get_architecture_config()
    arch_cfg["keep_ratios_eval"] = list(arm_cfg["keep_ratios"])
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "source_dataset": "VisA",
        "dataset": "VisA",
        "epoch": 1,
        "epochs_total": 10,
        "seed": PRIMARY_SEED,
        "arm_name": arm_name,
        "code_sha256": "deadbeef_v92",
        "manifest_sha256": "cafebabe_v92",
        "keep_schedule": arm_cfg["keep_schedule"],
        "use_tta_distill": bool(arm_cfg["use_tta_distill"]),
        "tta_start_epoch": 11,
        "use_hpa_dsr": bool(arm_cfg["use_hpa_dsr"]),
        "use_inter_pmax": bool(arm_cfg["use_inter_pmax"]),
        "inter_pmax_lambda": float(arm_cfg["inter_pmax_lambda"]),
        "lambda_text_anchor": float(arm_cfg.get("lambda_text_anchor", 0.20)),
        "anchor_mode": str(arm_cfg["anchor_mode"]),
        "anchor_keep_lora_b_zero": bool(arm_cfg["anchor_keep_lora_b_zero"]),
        "anchor_calib": bool(arm_cfg["anchor_calib"]),
        "amp": True,
        "amp_dtype": "bf16",
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
        **arch_cfg,
        "backbone_sha256": CLIP_SHA256,
        "state_dict": model.adapter_state_dict(),
    }


def test_v92_smooth_bounds_nonzero_extreme_gradients(clip_bundle):
    """1. Smooth sigmoid bounds keep gamma_w0 & UnitAxisSegLogitCalibrator gradients non-zero at extremes."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, _ = clip_bundle
    head = CLIPAnchoredLowRankHead(
        cm.visual.ln_post,
        cm.visual.proj,
        rank=32,
        alpha=32.0,
        rank_nl=32,
        alpha_nl=32.0,
        gamma_w0_init=0.25,
        gamma_w0_min=0.05,
        gamma_w0_max=0.45,
        learnable_gamma_w0=True,
        smooth_gamma_w0=True,
        nl_act="tanh",
        nl_dropout=0.10,
        post_ln_mode=False,
    ).train()
    with torch.no_grad():
        head.gamma_w0.fill_(4.0)
    gw0 = head.effective_gamma_w0()
    assert 0.05 < float(gw0.item()) < 0.45
    x = torch.randn(2, 8, 1024)
    y = head(x)
    y.square().sum().backward()
    assert head.gamma_w0.grad is not None and abs(float(head.gamma_w0.grad.item())) > 1e-5

    head.eval()
    with torch.no_grad():
        y_eval_1 = head(x)
        head.clear_folded()
        y_eval_unfolded = head(x)
        head.fold_weights()
        y_eval_folded = head(x)
    assert float((y_eval_1 - y_eval_folded).abs().max().item()) < 1e-5
    assert float((y_eval_unfolded - y_eval_folded).abs().max().item()) < 1e-5

    cal = UnitAxisSegLogitCalibrator(
        n_groups=3,
        init_scale=8.0,
        init_bias=(0.35, 0.40, 0.45),
        min_scale=2.0,
        max_scale=14.0,
        min_bias=-0.10,
        max_bias=0.80,
        threshold_centered=True,
        smooth_bounds=True,
    )
    with torch.no_grad():
        cal.log_scale.fill_(3.5)
        cal.bias.fill_(-3.5)
    s, b = cal.scale_and_bias(0)
    assert 2.0 < float(s.item()) < 14.0
    assert -0.10 < float(b.item()) < 0.80
    (s - b).backward()
    assert cal.log_scale.grad is not None and abs(float(cal.log_scale.grad[0].item())) > 1e-5
    assert cal.bias.grad is not None and abs(float(cal.bias.grad[0].item())) > 1e-5


def test_v92_zero_leak_seg_attn_dgem_and_tri_evidence(clip_bundle):
    """2. Detached seg_attn & det_gem_on_seg & m_seg_peak leak ZERO gradient to seg_proj; dGeM non-inverted."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v92_arm_cfg()
    model = _build_v92_model(cm, tok, arm_cfg).train()
    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle", "pcb1"])

    imgs = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    labels = torch.tensor([0, 1], dtype=torch.long)
    model.zero_grad(set_to_none=True)
    out = model.forward_predict(imgs, dataset_name="VisA", class_names=["candle", "pcb1"], return_aux=True)
    assert "det_head_logits" in out and "stage_det_patch_margins" in out
    assert len(out["stage_det_patch_margins"]) == model.n_groups

    # Loss ONLY on det_logits -> seg_proj MUST receive ZERO gradient (detached seg_attn + det_gem_on_seg + m_seg_peak)!
    loss_det = F.cross_entropy(out["det_logits"].float(), labels)
    loss_det.backward()
    seg_proj_grads = [
        float(p.grad.abs().max().item())
        for p in model.task_heads.seg_proj.parameters()
        if p.grad is not None
    ]
    seg_calib_grads = [
        float(p.grad.abs().max().item())
        for p in model.seg_logit_calib.parameters()
        if p.grad is not None
    ]
    assert not seg_proj_grads or max(seg_proj_grads) == 0.0, f"Gradient leaked to seg_proj: {seg_proj_grads}"
    assert not seg_calib_grads or max(seg_calib_grads) == 0.0, f"Gradient leaked to seg_logit_calib: {seg_calib_grads}"
    assert model.det_tri_cls_calib.log_scale.grad is not None
    assert float(model.det_tri_cls_calib.log_scale.grad.abs().max().item()) > 0.0

    # Verify dGeM gradient is negative (pushes beta UP) when anomaly has localized Seg peak while normal is quiet
    det_tok = F.normalize(torch.randn(2, 16, 768), dim=-1)
    fused_txt = F.normalize(torch.randn(2, 768, 2), dim=-1)
    sink_mask = torch.zeros(2, 16, dtype=torch.bool)
    seg_l = torch.zeros(2, 16, 2)
    seg_l[0, :, 0] = 2.0
    seg_l[0, :, 1] = -2.0  # Normal: flat negative (-4.0)
    seg_l[1, :, 0] = 2.0
    seg_l[1, :, 1] = -2.0
    seg_l[1, 5:7, 0] = -2.5
    seg_l[1, 5:7, 1] = 2.5  # Anomaly: sharp peak (+5.0)
    raw_p = torch.zeros((), requires_grad=True)
    raw_beta = torch.zeros((), requires_grad=True)
    logits = dustbin_cleaned_dual_gem_det_logits(
        det_tok, fused_txt, sink_mask, None, 2.5, raw_p, raw_beta,
        grid_side=4, unit_axis=True, ortho_diff=False,
        seg_logits_bn2=seg_l, seg_attn_tau=1.5, det_gem_on_seg=True,
        det_threshold_centered=True, gem_beta_max=0.50, gem_beta_shift=1.5,
    )
    F.cross_entropy(logits, labels).backward()
    assert raw_beta.grad is not None and float(raw_beta.grad.item()) < 0.0, (
        f"Expected dL/d(raw_beta) < 0 (pushes beta UP), got {raw_beta.grad.item()}"
    )


def test_v92_fine_blur_asymmetric_losses_det_contrast_and_anchor_policy(clip_bundle):
    """3. Fine-only 3x3 train blur, asymmetric mcap + bg_pos suppression, det patch contrast, & zero-origin + calib anchor."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    dec = ScaleAdaptiveDualKernelDecoder(
        decoder_mode="stationary_multiscale",
        blur_in_train=True,
        prob_space_smoothing=False,
        mid_kernel=5,
        mid_sigma=0.9,
        train_blur_fine_only=True,
    )
    st = [torch.randn(1, 2, 37, 37)]
    with torch.no_grad():
        p_train = dec(st, img_size=IMG_SIZE, test_mode=False, return_probs=True)
        p_eval = dec(st, img_size=IMG_SIZE, test_mode=True, return_probs=False)
    assert p_train.shape == (1, 2, IMG_SIZE, IMG_SIZE)
    assert p_eval.shape == (1, IMG_SIZE, IMG_SIZE)
    assert float((p_train[:, 1] - p_eval).abs().max().item()) > 1e-3

    # Asymmetric mcap: -8 confident BG (+ +4 FG < 5) is untouched under neg_margin_cap=12 & pos_margin_cap=5
    logits_neg8 = torch.zeros(2, 2, 37, 37)
    logits_neg8[:, 0] = 4.0
    logits_neg8[:, 1] = -4.0  # margin = -8.0 everywhere
    logits_neg8[1, 0, 10:15, 10:15] = -2.0
    logits_neg8[1, 1, 10:15, 10:15] = 2.0  # anom margin = +4.0 < pos_margin_cap=5.0 & fg - max_n = +12 > 3.0
    mask = torch.zeros(2, 1, IMG_SIZE, IMG_SIZE)
    mask[1, 0, 140:210, 140:210] = 1.0
    labels = torch.tensor([0, 1], dtype=torch.long)

    l_asym = logit_calibrated_normal_peak_loss(
        logits_neg8, mask, labels,
        norm_cap=-3.5, margin_cap=6.0, pos_margin_cap=5.0, neg_margin_cap=12.0,
        bg_pos_weight=0.35, norm_weight=0.20, zero_offset_peak=True, intra_auc_weight=0.0,
    )
    assert float(l_asym.item()) == 0.0, f"Expected exact 0 penalty on -8 BG under neg_margin_cap=12, got {l_asym.item()}"

    logits_fg7 = logits_neg8.clone()
    logits_fg7[1, 0, 10:15, 10:15] = -3.5
    logits_fg7[1, 1, 10:15, 10:15] = 3.5  # margin = +7.0 > pos_margin_cap=5.0
    l_fg7 = logit_calibrated_normal_peak_loss(
        logits_fg7, mask, labels,
        norm_cap=-3.5, margin_cap=6.0, pos_margin_cap=5.0, neg_margin_cap=12.0,
        bg_pos_weight=0.35, norm_weight=0.20, zero_offset_peak=True, intra_auc_weight=0.0,
    )
    assert float(l_fg7.item()) > 0.0, "Expected pos_margin_cap=5.0 to penalize +7.0 FG"

    logits_pos_bg = logits_neg8.clone()
    logits_pos_bg[0, 0] = -0.3
    logits_pos_bg[0, 1] = 0.3  # margin = +0.6 on normal -> penalized by both norm_cap & bg_pos_weight
    l_pos_bg = logit_calibrated_normal_peak_loss(
        logits_pos_bg, mask, labels,
        norm_cap=-3.5, pos_margin_cap=5.0, neg_margin_cap=12.0,
        bg_pos_weight=0.35, norm_weight=0.20, zero_offset_peak=True,
    )
    assert float(l_pos_bg.item()) > 0.1

    l_bce_v92 = region_balanced_logit_bce_37(logits_pos_bg, mask, fg_weight=0.35, use_any_fg=True)
    assert torch.isfinite(l_bce_v92)

    m_cap = det_stage_margin_cap_loss([torch.tensor([[-4.0, 4.0]])], margin_cap=5.0)
    assert abs(float(m_cap.item()) - 9.0) < 1e-4

    m_patch = [torch.randn(2, 1369, requires_grad=True)]
    l_pat = det_patch_spatial_contrast_loss(m_patch, mask, labels)
    l_pat.backward()
    assert m_patch[0].grad is not None and float(m_patch[0].grad.abs().max().item()) > 0.0

    # Anchor policy: keep_lora_b_zero_origin=True & anchor_calib=True
    cm, tok = clip_bundle
    arm_cfg = _v92_arm_cfg()
    model = _build_v92_model(cm, tok, arm_cfg).train()
    with torch.no_grad():
        model.task_heads.seg_proj[0].lora_B_nl.fill_(1.5)
        model.seg_logit_calib.log_scale.fill_(0.3)
    anchor = ZeroOriginFamilySafeAnchor(model, rho=0.10)
    anchor.snapshot_current_as_origin(
        model, anchor_all_visual=True, epoch=3, anchor_lora_a=True,
        anchor_text_and_qk=True, keep_lora_b_zero_origin=True, anchor_calib=True,
    )
    assert anchor.origin_kinds["task_heads.seg_proj.0.lora_B_nl"] == "zero"
    assert float(anchor.origin["task_heads.seg_proj.0.lora_B_nl"].abs().max().item()) == 0.0
    assert anchor.origin_kinds["seg_logit_calib.log_scale"] == "epoch3"
    assert anchor.origin_kinds["det_logit_calib.bias"] == "epoch3"


def test_v92_param_budget_strict_all_six_ckpts_roundtrip_and_cuda_gate(clip_bundle, tmp_path: Path):
    """4. Canonical v9.2 == 1,679,749 params (8.40x), 0 head LN biases, strict=True v8.3..v9.1 ckpts, roundtrip & cuda_gate."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v92_arm_cfg()
    model = _build_v92_model(cm, tok, arm_cfg)
    bd = model.parameter_breakdown()
    assert bd["total_trainable"] == 1_679_749, f"Expected 1,679,749 v9.2 params, got {bd}"
    assert bd["active_requires_grad"] == 1_679_749
    assert bd["total_trainable"] <= 11_110_000 / PARAM_REDUCTION_MIN_X
    component_sum = sum(
        v for k, v in bd.items() if k not in ("total_trainable", "active_requires_grad")
    )
    assert component_sum == bd["total_trainable"], f"Breakdown sum {component_sum} != {bd['total_trainable']}"
    assert model.get_architecture_config()["arch_version"] == "v9.2-GroundedDualOrtho"
    assert not any(
        n.startswith("task_heads.") and "_layer_norms." in n and n.endswith(".bias")
        for n in model.adapter_parameter_names()
    )

    expected = [
        ("outputs/stage2_v8_3_rootfixed/adapter_e12.pth", 2_143_327),
        ("outputs/stage2_v8_4_tier2/adapter_e12.pth", 2_143_327),
        ("outputs/stage2_v8_4b_dualvv/adapter_e15.pth", 1_839_954),
        ("outputs/stage2_v8_5_hybridvv/adapter_e12.pth", 1_856_480),
        ("outputs/stage2_v9_0_orthounit/adapter_e12.pth", 1_856_481),
        ("outputs/stage2_v9_1_dual_orthounit/adapter_e12.pth", 1_856_483),
    ]
    for rel_path, expected_params in expected:
        ckpt_path = NEXTGEN_ROOT / rel_path
        assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
        with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
            loaded, _ = load_model_from_checkpoint(ckpt_path, target_dataset="BTAD", device="cpu")
        assert loaded.parameter_breakdown()["total_trainable"] == expected_params

    # v9.2 save/load roundtrip + 0 eval text calls
    model.eval()
    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
    payload = _make_v92_payload(model, arm_cfg)
    ckpt_p = tmp_path / "v92_roundtrip.pth"
    torch.save(payload, ckpt_p)
    with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
        reloaded, _ = load_model_from_checkpoint(ckpt_p, target_dataset="MVTec", device="cpu")
    assert reloaded.get_architecture_config()["arch_version"] == "v9.2-GroundedDualOrtho"
    assert reloaded.parameter_breakdown()["total_trainable"] == 1_679_749
    assert reloaded.task_heads.det_proj[0].alpha_nl == 32.0
    assert reloaded.task_heads.det_proj[0].scale_nl == 1.0

    calls = {"resblock0": 0, "tok_emb": 0}
    hk1 = cm.transformer.resblocks[0].register_forward_hook(lambda _m, _i, _o: calls.__setitem__("resblock0", calls["resblock0"] + 1))
    hk2 = cm.token_embedding.register_forward_hook(lambda _m, _i, _o: calls.__setitem__("tok_emb", calls["tok_emb"] + 1))
    try:
        x_test = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
        reloaded.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
        calls["resblock0"] = 0; calls["tok_emb"] = 0
        with torch.no_grad():
            s0, d0 = model.forward_predict(x_test, dataset_name="VisA", class_names=["candle"], test_mode=True)
            s1, d1 = reloaded.forward_predict(x_test, dataset_name="VisA", class_names=["candle"], test_mode=True)
        assert calls["resblock0"] == 0 and calls["tok_emb"] == 0
    finally:
        hk1.remove(); hk2.remove()
    assert float((s0 - s1).abs().max().item()) < 1e-6
    assert float((d0 - d1).abs().max().item()) < 1e-6

    arch_cfg = model.get_architecture_config()
    arch_cfg["keep_ratios_eval"] = list(arm_cfg["keep_ratios"])
    validate_resume_contract(
        payload, dataset="VisA", seed=PRIMARY_SEED, arm_name="A5_full",
        code_sha="deadbeef_v92", manifest_sha="cafebabe_v92", arch_cfg=arch_cfg,
        keep_schedule=arm_cfg["keep_schedule"], use_amp=True, amp_dtype="bf16",
        use_tta_distill=False, tta_start_epoch=11, use_hpa_dsr=False,
        use_inter_pmax=False, inter_pmax_lambda=0.25, lambda_text_anchor=0.20, anchor_mode="epoch3",
    )
    bad_payload = dict(payload)
    bad_payload["det_tri_evidence"] = False
    with pytest.raises(ValueError, match="det_tri_evidence"):
        validate_resume_contract(
            bad_payload, dataset="VisA", seed=PRIMARY_SEED, arm_name="A5_full",
            code_sha="deadbeef_v92", manifest_sha="cafebabe_v92", arch_cfg=arch_cfg,
            keep_schedule=arm_cfg["keep_schedule"], use_amp=True, amp_dtype="bf16",
            use_tta_distill=False, tta_start_epoch=11, use_hpa_dsr=False,
            use_inter_pmax=False, inter_pmax_lambda=0.25, lambda_text_anchor=0.20, anchor_mode="epoch3",
        )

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
        arm_name="A5_full", batch_sizes=[4], warmup=1, iters=1, runs_path=tmp_path / "gate_v92.jsonl"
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
    assert _FakeCand.captured["det_tri_evidence"] is True
    assert _FakeCand.captured["det_gem_on_seg"] is True
    assert _FakeCand.captured["zero_head_ln_bias"] is True
    assert _FakeCand.captured["det_nl_rank"] == 32
    assert _FakeCand.captured["det_nl_act"] == "tanh"


def test_v92_five_step_real_visa_cpu_probe_and_ckpt_parity(clip_bundle, tmp_path: Path):
    """5. 5-step real-VisA CPU probe: finite losses, det_patch_contrast > 0, anchor<=0.10, 0 CLIP grads, ckpt parity."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v92_arm_cfg()
    model = _build_v92_model(cm, tok, arm_cfg).train()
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
    for step_idx in range(1, 6):
        batch = next(it)
        if step_idx == 3:
            anchor.snapshot_current_as_origin(
                model, anchor_all_visual=True, epoch=3,
                anchor_lora_a=arm_cfg["anchor_lora_a"],
                anchor_text_and_qk=arm_cfg["anchor_text_and_qk"],
                keep_lora_b_zero_origin=arm_cfg["anchor_keep_lora_b_zero"],
                anchor_calib=arm_cfg["anchor_calib"],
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
            bal_bce_fg_weight=arm_cfg["bal_bce_fg_weight"],
            bal_bce_any_fg=arm_cfg["bal_bce_any_fg"],
            lambda_stage_seg=arm_cfg["lambda_stage_seg"],
            lambda_stage_det=arm_cfg["lambda_stage_det"],
            lambda_det_margin_cap=arm_cfg["lambda_det_margin_cap"],
            det_margin_cap=arm_cfg["det_margin_cap"],
            lambda_det_patch_contrast=arm_cfg["lambda_det_patch_contrast"],
            use_logit_norm_cap=arm_cfg["use_logit_norm_cap"],
            logit_norm_cap_lambda=arm_cfg["logit_norm_cap_lambda"],
            logit_norm_cap_norm_cap=arm_cfg["logit_norm_cap_norm_cap"],
            logit_norm_cap_margin_cap=arm_cfg["logit_norm_cap_margin_cap"],
            logit_norm_cap_norm_weight=arm_cfg["logit_norm_cap_norm_weight"],
            logit_norm_cap_inter_margin=arm_cfg["logit_norm_cap_inter_margin"],
            logit_norm_cap_zero_offset=arm_cfg["logit_norm_cap_zero_offset"],
            logit_norm_cap_intra_auc=arm_cfg["logit_norm_cap_intra_auc"],
            logit_norm_cap_pos_margin_cap=arm_cfg["logit_norm_cap_pos_margin_cap"],
            logit_norm_cap_neg_margin_cap=arm_cfg["logit_norm_cap_neg_margin_cap"],
            logit_norm_cap_bg_pos_weight=arm_cfg["logit_norm_cap_bg_pos_weight"],
            det_label_smoothing=arm_cfg["det_label_smoothing"],
        )
        assert not stats["skipped_nonfinite"], f"Step {step_idx} skipped non-finite"
        for lk in (
            "task_loss", "loss_seg", "loss_det", "loss_bal_bce",
            "loss_stage_seg", "loss_stage_det", "loss_det_patch_contrast", "loss_text_anchor",
        ):
            assert torch.isfinite(torch.tensor(stats[lk])), f"Non-finite {lk} at step {step_idx}"
        assert stats["max_effective_anchor_ratio"] <= 0.10 + 1e-6

    assert anchor.origin_kinds["task_heads.seg_proj.0.lora_B_nl"] == "zero"
    assert anchor.origin_kinds["seg_logit_calib.log_scale"] == "epoch3"
    assert model.det_tri_cls_calib.bias.grad is not None

    for name, p in model.clipmodel.named_parameters():
        assert p.grad is None, f"Frozen CLIP parameter {name} received gradient!"

    ckpt_p = tmp_path / "v92_visa_probe.pth"
    torch.save(_make_v92_payload(model, arm_cfg), ckpt_p)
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
