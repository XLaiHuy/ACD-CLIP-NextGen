"""Verification suite for v9.2b-DecoupledDualOrtho (Decoupled Smooth Bounded Seg-Peak, Balanced CE, strict=True v8.3..v9.2 ckpts, 5-step VisA)."""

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

import run_benchmark as run_mod
from src.clip_backbone import load_frozen_clip
from src.config import CLIP_SHA256, IMG_SIZE, PARAM_REDUCTION_MIN_X, PRIMARY_SEED, seed_everything
from src.data import ZSADSourceTrainDataset, load_manifest
from src.evaluate import load_model_from_checkpoint
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules import ZeroOriginFamilySafeAnchor
from src.train import (
    CHECKPOINT_SCHEMA_VERSION,
    _seed_dataloader_worker,
    build_optimizer,
    compute_det_class_balance_weights,
    set_soft_prompt_trainable,
    train_one_step,
    validate_resume_contract,
)


@pytest.fixture(scope="module")
def clip_bundle():
    seed_everything(PRIMARY_SEED, num_threads=2)
    return load_frozen_clip(img_size=IMG_SIZE, device="cpu")


def _v92b_arm_cfg() -> dict:
    """Frozen canonical v9.2b-DecoupledDualOrtho A5_full config for historical regression parity."""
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
        "train_blur_fine_only": False,
        "unit_axis_seg_head": True,
        "ortho_seg_diff": True,
        "use_seg_prior_bias": False,
        "unit_axis_eps_delta": 0.15,
        "smooth_calib_bounds": False,
        "seg_calib_init_scale": 10.0,
        "seg_calib_init_bias": (0.30, 0.30, 0.40),
        "seg_calib_min_scale": 2.0,
        "seg_calib_max_scale": 18.0,
        "seg_calib_min_bias": -0.10,
        "seg_calib_max_bias": 0.75,
        "seg_calib_threshold_centered": True,
        "calib_lr": 3e-3,
        "unit_axis_det_head": True,
        "ortho_det_diff": True,
        "det_calib_init_scale": 5.0,
        "det_calib_init_bias": 0.08,
        "det_calib_min_scale": 1.5,
        "det_calib_max_scale": 8.0,
        "det_calib_min_bias": 0.02,
        "det_calib_max_bias": 0.35,
        "det_calib_threshold_centered": True,
        "det_gem_beta_max": 0.15,
        "det_gem_beta_shift": 1.5,
        "det_seg_attn_tau": 0.0,
        "det_gem_on_seg": False,
        "det_tri_evidence": False,
        "det_tri_weights": (0.35, 0.35, 0.30),
        "det_seg_peak_fusion": True,
        "det_seg_peak_weight": 0.35,
        "det_seg_peak_center": 0.5,
        "det_seg_peak_scale": 3.0,
        "det_label_smoothing": 0.05,
        "det_class_balance": True,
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
        "det_nl_rank": 64,
        "det_nl_alpha": 64.0,
        "det_nl_act": "leaky_relu",
        "head_nl_dropout": 0.0,
        "zero_head_ln_bias": True,
        "smooth_head_gamma_w0": True,
        "stage_ln_clip_last_only": False,
        "post_ln_head_mode": False,
        "seg_stage2_post_ln": False,
        "seg_gamma_w0_inits": (0.05, 0.05, 0.35),
        "det_gamma_w0_inits": (0.05, 0.05, 0.40),
        "seg_gamma_w0_mins": (0.05, 0.05, 0.25),
        "det_gamma_w0_mins": (0.05, 0.05, 0.25),
        "seg_gamma_w0_maxs": (0.05, 0.05, 0.50),
        "det_gamma_w0_maxs": (0.05, 0.05, 0.60),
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
        "bal_bce_fg_weight": 0.45,
        "bal_bce_any_fg": False,
        "lambda_stage_seg": 0.25,
        "lambda_stage_det": 0.20,
        "lambda_det_margin_cap": 0.05,
        "det_margin_cap": 4.0,
        "lambda_det_patch_contrast": 0.0,
        "use_logit_norm_cap": True,
        "logit_norm_cap_lambda": 0.35,
        "logit_norm_cap_norm_cap": -3.5,
        "logit_norm_cap_margin_cap": 6.0,
        "logit_norm_cap_norm_weight": 0.20,
        "logit_norm_cap_inter_margin": 3.0,
        "logit_norm_cap_zero_offset": True,
        "logit_norm_cap_intra_auc": 0.15,
        "logit_norm_cap_pos_margin_cap": 6.0,
        "logit_norm_cap_neg_margin_cap": 8.5,
        "logit_norm_cap_bg_pos_weight": 0.10,
        "anchor_mode": "epoch3",
        "anchor_lambda": 0.002,
        "anchor_lora_a": True,
        "anchor_text_and_qk": True,
        "anchor_keep_lora_b_zero": False,
        "anchor_calib": False,
        "lr_gamma": 0.85,
        "weight_decay": 1e-4,
        "keep_schedule": "fixed_eval",
    }


def _build_model_from_cfg(clip_model, tokenize, arm_cfg: dict) -> SparseSubProtoCoPSACDCLIP:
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
        det_seg_peak_fusion=arm_cfg["det_seg_peak_fusion"],
        det_seg_peak_weight=arm_cfg["det_seg_peak_weight"],
        det_seg_peak_center=arm_cfg["det_seg_peak_center"],
        det_seg_peak_scale=arm_cfg["det_seg_peak_scale"],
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


def _make_v92b_payload(model: SparseSubProtoCoPSACDCLIP, arm_cfg: dict, *, arm_name: str = "A5_full") -> dict:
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
        "code_sha256": "deadbeef_v92b",
        "manifest_sha256": "cafebabe_v92b",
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
        "det_class_balance": bool(arm_cfg["det_class_balance"]),
        "amp": True,
        "amp_dtype": "bf16",
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
        **arch_cfg,
        "backbone_sha256": CLIP_SHA256,
        "state_dict": model.adapter_state_dict(),
    }


def test_v92b_param_budget_mutual_exclusion_and_class_balance(clip_bundle):
    """1. Exact v9.2b param budget (1,851,875), 0 head LN biases, mutual exclusion & VisA class weights."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v92b_arm_cfg()
    model = _build_model_from_cfg(cm, tok, arm_cfg)

    bd = model.parameter_breakdown()
    assert bd["total_trainable"] == 1_851_875, f"Expected exact 1,851,875 params, got {bd}"
    assert bd["active_requires_grad"] == 1_851_875
    assert bd["total_trainable"] <= 11_110_000 / PARAM_REDUCTION_MIN_X
    component_sum = sum(
        v for k, v in bd.items() if k not in ("total_trainable", "active_requires_grad")
    )
    assert component_sum == bd["total_trainable"], f"Breakdown mismatch: {component_sum} != {bd['total_trainable']}"
    assert model.get_architecture_config()["arch_version"] == "v9.2b-DecoupledDualOrtho"
    assert model.det_tri_cls_calib is None
    assert not any(
        n.startswith("task_heads.") and "_layer_norms." in n and n.endswith(".bias")
        for n in model.adapter_parameter_names()
    )
    for g in (0, 1):
        assert not isinstance(model.task_heads.seg_proj[g].gamma_w0, nn.Parameter)
        assert not isinstance(model.task_heads.det_proj[g].gamma_w0, nn.Parameter)
        assert abs(float(model.task_heads.seg_proj[g].effective_gamma_w0().item()) - 0.05) < 1e-6
        assert abs(float(model.task_heads.det_proj[g].effective_gamma_w0().item()) - 0.05) < 1e-6

    # Validation guards
    with pytest.raises(ValueError, match="mutually exclusive"):
        SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, det_tri_evidence=True, det_seg_peak_fusion=True)
    with pytest.raises(ValueError, match="det_seg_peak_weight"):
        SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, det_seg_peak_fusion=True, det_seg_peak_weight=1.2)
    with pytest.raises(ValueError, match="det_seg_peak_scale"):
        SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, det_seg_peak_fusion=True, det_seg_peak_scale=0.0)

    # VisA manifest balance weights & edge cases
    w_visa = compute_det_class_balance_weights(load_manifest("VisA"))
    assert w_visa is not None and w_visa.shape == (2,)
    assert abs(float(w_visa[0].item()) - 1.1237006) < 1e-4
    assert abs(float(w_visa[1].item()) - 0.9008333) < 1e-4
    assert compute_det_class_balance_weights([{"label": 0}, {"label": 0}]) is None


def test_v92b_decoupled_seg_peak_math_parity_and_zero_grad_leak(clip_bundle):
    """2. Exact bounded smooth seg-peak fusion math parity & 0.0 gradient leak to seg_proj/calib/decoder."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    base_cfg = _v92b_arm_cfg()

    for dec_mode in ("stationary_multiscale", "adaptive"):
        cfg = dict(base_cfg)
        cfg["decoder_mode"] = dec_mode
        model = _build_model_from_cfg(cm, tok, cfg).train()
        model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle", "pcb1"])

        imgs = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        labels = torch.tensor([0, 1], dtype=torch.long)
        model.zero_grad(set_to_none=True)
        out = model.forward_predict(imgs, dataset_name="VisA", class_names=["candle", "pcb1"], return_aux=True)

        # Manual math parity check
        with torch.no_grad():
            seg_37 = out["seg_logits_37_mean"].detach().float()
            sm_37 = model.decoder._smooth_tensor(seg_37, seg_37)
            m_seg_flat = (sm_37[:, 1] - sm_37[:, 0]).flatten(1)
            eff_s = out["sink_mask"] & (~out["sink_mask"].all(dim=-1, keepdim=True))
            m_seg_flat = m_seg_flat.masked_fill(eff_s, -1e9)
            k_top = max(1, int(round(0.005 * m_seg_flat.shape[1])))
            m_pk_raw = 0.70 * m_seg_flat.max(dim=1).values + 0.30 * torch.topk(m_seg_flat, k=k_top, dim=1).values.mean(dim=1)
            m_pk_bnd = 3.0 * torch.tanh((m_pk_raw - 0.5) / 3.0)
            m_head = (out["det_head_logits"][:, 1] - out["det_head_logits"][:, 0]).float()
            expected_margin = 0.65 * m_head + 0.35 * m_pk_bnd
            actual_margin = (out["det_logits"][:, 1] - out["det_logits"][:, 0]).float()
            assert float((actual_margin - expected_margin).abs().max().item()) < 1e-5, (
                f"{dec_mode}: fused margin mismatch {(actual_margin - expected_margin).abs().max().item()}"
            )

        # Loss on det_logits MUST leak zero grad into seg_proj, seg_logit_calib & decoder (even adaptive!)
        F.cross_entropy(out["det_logits"].float(), labels).backward()
        for mod_name, mod in (
            ("seg_proj", model.task_heads.seg_proj),
            ("seg_logit_calib", model.seg_logit_calib),
            ("decoder", model.decoder),
        ):
            grads = [float(p.grad.abs().max().item()) for p in mod.parameters() if p.grad is not None]
            assert not grads or max(grads) == 0.0, f"{dec_mode}: gradient leaked to {mod_name}: {grads}"

    # Verify loss_det supervises det_head_logits ONLY (identical across det_seg_peak_weight=0.35 vs 0.85)
    m_ind = _build_model_from_cfg(cm, tok, base_cfg).eval()
    m_ind.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle", "pcb1"])
    opt_ind = build_optimizer(m_ind, lr=1e-3, text_lr=1.5e-4, soft_prompt_lr=5e-5, calib_lr=3e-3, weight_decay=1e-4)
    sd_init = {k: v.clone() for k, v in m_ind.adapter_state_dict().items()}
    fake_b = {
        "image": torch.randn(2, 3, IMG_SIZE, IMG_SIZE),
        "mask": torch.zeros(2, 1, IMG_SIZE, IMG_SIZE),
        "label": torch.tensor([0, 1], dtype=torch.long),
        "class_name": ["candle", "pcb1"],
    }
    fake_b["mask"][1, 0, 100:150, 100:150] = 1.0
    m_ind.det_seg_peak_weight = 0.35
    st_35 = train_one_step(m_ind, fake_b, "VisA", opt_ind, use_tta_distill=False, det_label_smoothing=0.05)
    m_ind.load_adapter_state_dict(sd_init, strict=True)
    m_ind.det_seg_peak_weight = 0.85
    st_85 = train_one_step(m_ind, fake_b, "VisA", opt_ind, use_tta_distill=False, det_label_smoothing=0.05)
    assert abs(st_35["loss_det"] - st_85["loss_det"]) < 1e-6


def test_v92b_strict_load_all_seven_ckpts_roundtrip_zero_text_and_cuda_gate(clip_bundle, tmp_path: Path):
    """3. strict=True load of all 7 ckpts (v8.3..v9.2), v9.2b roundtrip, resume validation & cuda_gate."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v92b_arm_cfg()
    model = _build_model_from_cfg(cm, tok, arm_cfg)

    expected = [
        ("outputs/stage2_v8_3_rootfixed/adapter_e12.pth", 2_143_327),
        ("outputs/stage2_v8_4_tier2/adapter_e12.pth", 2_143_327),
        ("outputs/stage2_v8_4b_dualvv/adapter_e15.pth", 1_839_954),
        ("outputs/stage2_v8_5_hybridvv/adapter_e12.pth", 1_856_480),
        ("outputs/stage2_v9_0_orthounit/adapter_e12.pth", 1_856_481),
        ("outputs/stage2_v9_1_dual_orthounit/adapter_e12.pth", 1_856_483),
        ("outputs/stage2_v9_2_grounded_dual_ortho/adapter_e10.pth", 1_679_749),
    ]
    for rel_path, expected_params in expected:
        ckpt_path = NEXTGEN_ROOT / rel_path
        assert ckpt_path.exists(), f"Missing historical checkpoint: {ckpt_path}"
        with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
            loaded, _ = load_model_from_checkpoint(ckpt_path, target_dataset="BTAD", device="cpu")
        assert loaded.parameter_breakdown()["total_trainable"] == expected_params

    # v9.2b save/load roundtrip + 0 eval text calls
    model.eval()
    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
    payload = _make_v92b_payload(model, arm_cfg)
    ckpt_p = tmp_path / "v92b_roundtrip.pth"
    torch.save(payload, ckpt_p)
    with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
        reloaded, _ = load_model_from_checkpoint(ckpt_p, target_dataset="MVTec", device="cpu")
    assert reloaded.get_architecture_config()["arch_version"] == "v9.2b-DecoupledDualOrtho"
    assert reloaded.parameter_breakdown()["total_trainable"] == 1_851_875
    assert reloaded.det_seg_peak_fusion is True and reloaded.det_tri_evidence is False
    assert reloaded.task_heads.det_proj[0].rank_nl == 64

    calls = {"resblock0": 0, "tok_emb": 0}
    hk1 = cm.transformer.resblocks[0].register_forward_hook(lambda _m, _i, _o: calls.__setitem__("resblock0", calls["resblock0"] + 1))
    hk2 = cm.token_embedding.register_forward_hook(lambda _m, _i, _o: calls.__setitem__("tok_emb", calls["tok_emb"] + 1))
    try:
        x_test = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
        reloaded.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
        calls["resblock0"] = 0
        calls["tok_emb"] = 0
        with torch.no_grad():
            s0, d0 = model.forward_predict(x_test, dataset_name="VisA", class_names=["candle"], test_mode=True)
            s1, d1 = reloaded.forward_predict(x_test, dataset_name="VisA", class_names=["candle"], test_mode=True)
        assert calls["resblock0"] == 0 and calls["tok_emb"] == 0
    finally:
        hk1.remove()
        hk2.remove()
    assert float((s0 - s1).abs().max().item()) < 1e-6
    assert float((d0 - d1).abs().max().item()) < 1e-6

    # Resume validation catches drift in v9.2b fields & det_class_balance
    arch_cfg = model.get_architecture_config()
    arch_cfg["keep_ratios_eval"] = list(arm_cfg["keep_ratios"])
    validate_resume_contract(
        payload, dataset="VisA", seed=PRIMARY_SEED, arm_name="A5_full",
        code_sha="deadbeef_v92b", manifest_sha="cafebabe_v92b", arch_cfg=arch_cfg,
        keep_schedule=arm_cfg["keep_schedule"], use_amp=True, amp_dtype="bf16",
        use_tta_distill=False, tta_start_epoch=11, use_hpa_dsr=False,
        use_inter_pmax=False, inter_pmax_lambda=0.25, lambda_text_anchor=0.20,
        anchor_mode="epoch3", det_class_balance=True,
    )
    for bad_key, bad_val in (
        ("det_seg_peak_fusion", False),
        ("det_seg_peak_weight", 0.50),
        ("det_seg_peak_center", 0.0),
        ("det_seg_peak_scale", 5.0),
        ("det_class_balance", False),
    ):
        bad_payload = dict(payload)
        bad_payload[bad_key] = bad_val
        with pytest.raises(ValueError, match=bad_key):
            validate_resume_contract(
                bad_payload, dataset="VisA", seed=PRIMARY_SEED, arm_name="A5_full",
                code_sha="deadbeef_v92b", manifest_sha="cafebabe_v92b", arch_cfg=arch_cfg,
                keep_schedule=arm_cfg["keep_schedule"], use_amp=True, amp_dtype="bf16",
                use_tta_distill=False, tta_start_epoch=11, use_hpa_dsr=False,
                use_inter_pmax=False, inter_pmax_lambda=0.25, lambda_text_anchor=0.20,
                anchor_mode="epoch3", det_class_balance=True,
            )

    # cmd_cuda_gate forwards v9.2b kwargs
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
        arm_name="A5_full", batch_sizes=[4], warmup=1, iters=1, runs_path=tmp_path / "gate_v92b.jsonl"
    )
    with patch.object(
        run_mod, "_build_ref_baseline_model",
        side_effect=lambda *a, **k: (_FakeA15(), lambda m, ds, dev: {"candle": torch.ones(3, 768, 2)}),
    ), patch.object(
        run_mod, "load_frozen_clip", return_value=(nn.Identity(), lambda s: s),
    ), patch.object(
        run_mod, "SparseSubProtoCoPSACDCLIP", side_effect=lambda c_m, **kw: _FakeCand(c_m, **kw),
    ), patch.object(
        run_mod, "parse_arm_model_kwargs", return_value=arm_cfg,
    ), patch.object(
        run_mod, "get_stratified_minibatch", return_value=fake_batch,
    ):
        rc = run_mod.cmd_cuda_gate(gate_args)
    assert rc == 2
    assert _FakeCand.captured["det_seg_peak_fusion"] is True
    assert _FakeCand.captured["det_seg_peak_weight"] == 0.35
    assert _FakeCand.captured["det_seg_peak_center"] == 0.5
    assert _FakeCand.captured["det_seg_peak_scale"] == 3.0
    assert _FakeCand.captured["det_tri_evidence"] is False
    assert _FakeCand.captured["det_gem_on_seg"] is False
    assert _FakeCand.captured["zero_head_ln_bias"] is True
    assert _FakeCand.captured["det_nl_rank"] == 64
    assert _FakeCand.captured["det_nl_act"] == "leaky_relu"


def test_v92b_five_step_real_visa_cpu_probe_and_ckpt_parity(clip_bundle, tmp_path: Path):
    """4. 5-step real-VisA CPU probe: balanced CE, epoch3 lora_B & unanchored calib, anchor<=0.10, 0 CLIP grads."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = _v92b_arm_cfg()
    model = _build_model_from_cfg(cm, tok, arm_cfg).train()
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
    det_ce_weight = compute_det_class_balance_weights(train_ds.meta) if arm_cfg["det_class_balance"] else None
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
            det_ce_weight=det_ce_weight,
        )
        assert not stats["skipped_nonfinite"], f"Step {step_idx} skipped non-finite"
        for lk in (
            "task_loss", "loss_seg", "loss_det", "loss_bal_bce",
            "loss_stage_seg", "loss_stage_det", "loss_text_anchor",
        ):
            assert torch.isfinite(torch.tensor(stats[lk])), f"Non-finite {lk} at step {step_idx}"
        assert stats["max_effective_anchor_ratio"] <= 0.10 + 1e-6

    assert anchor.origin_kinds["task_heads.seg_proj.0.lora_B_nl"] == "epoch3"
    assert anchor.origin_kinds["seg_logit_calib.log_scale"] == "unanchored"

    for name, p in model.clipmodel.named_parameters():
        assert p.grad is None, f"Frozen CLIP parameter {name} received gradient!"

    ckpt_p = tmp_path / "v92b_visa_probe.pth"
    torch.save(_make_v92b_payload(model, arm_cfg), ckpt_p)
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
