"""Verification suite for v10-Balanced-PeerCLIP (Post-LN Tanh Heads, Non-Local Peer Centering, Grayscale Parity, Fast Eval, 3-step VisA)."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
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
from src.data import CLIP_MEAN, CLIP_STD, RandomGrayscaleTransform, ZSADSourceTrainDataset, load_manifest
from src.evaluate import evaluate_dataset, load_model_from_checkpoint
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


def _build_v10_model(clip_model, tokenize, arm_cfg: dict) -> SparseSubProtoCoPSACDCLIP:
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
        seg_nl_act=arm_cfg["seg_nl_act"],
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
        nl_gate_init=arm_cfg.get("nl_gate_init", -1.1),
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
        use_peer_centering=arm_cfg["use_peer_centering"],
        peer_centering_weight=arm_cfg["peer_centering_weight"],
        peer_topk=arm_cfg["peer_topk"],
        peer_excl_radius=arm_cfg["peer_excl_radius"],
        peer_sim_thresh=arm_cfg["peer_sim_thresh"],
        peer_sim_temp=arm_cfg["peer_sim_temp"],
        peer_mode=arm_cfg.get("peer_mode", "mean"),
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


def _make_v10_payload(model: SparseSubProtoCoPSACDCLIP, arm_cfg: dict, *, arm_name: str = "A5_full") -> dict:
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
        "code_sha256": "deadbeef_v10",
        "manifest_sha256": "cafebabe_v10",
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
        "amp_dtype": "fp16",
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
        **arch_cfg,
        "backbone_sha256": CLIP_SHA256,
        "state_dict": model.adapter_state_dict(),
    }


def test_v10_balanced_param_budget_postln_and_guards(clip_bundle):
    """1. Exact v10-Balanced param budget <= 1,851,875, post_ln tanh heads across all 3 stages & peer guards."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = run_mod.parse_arm_model_kwargs("A5_full")
    model = _build_v10_model(cm, tok, arm_cfg)

    bd = model.parameter_breakdown()
    assert bd["total_trainable"] <= 1_851_875, f"Param regression: {bd['total_trainable']} > 1,851,875"
    assert bd["active_requires_grad"] == bd["total_trainable"]
    assert bd["total_trainable"] <= 11_110_000 / PARAM_REDUCTION_MIN_X
    component_sum = sum(v for k, v in bd.items() if k not in ("total_trainable", "active_requires_grad"))
    assert component_sum == bd["total_trainable"]

    cfg = model.get_architecture_config()
    assert cfg["arch_version"] == "v11-CleanCore"
    assert cfg["post_ln_head_mode"] is True
    assert cfg["seg_nl_act"] == "tanh" and cfg["det_nl_act"] == "tanh"
    assert cfg["use_peer_centering"] is False
    assert cfg["peer_mode"] == "q25_norm_gate"
    assert cfg["nl_gate_max"] == 0.55 and cfg["nl_gate_init"] == -0.4
    assert cfg["text_levels"] == [8, 10, 12]
    assert arm_cfg["smooth_calib_bounds"] is True
    assert arm_cfg["seg_calib_max_scale"] == 13.0
    assert arm_cfg["seg_calib_max_bias"] == 0.35
    assert arm_cfg["dw_max_w"] == 0.30
    assert arm_cfg["decoder_mid_kernel"] == 5 and arm_cfg["decoder_mid_sigma"] == 0.9
    a5_flags = run_mod.ABLATION_ARMS["A5_full"]
    assert a5_flags[a5_flags.index("--phys_aug_prob") + 1] == "0.25"
    assert arm_cfg["hybrid_squared_fg_dice"] is False
    assert arm_cfg["lambda_bal_bce"] == 0.0
    assert arm_cfg["lambda_stage_seg"] == 0.25
    assert arm_cfg["stage_seg_clean"] is True
    assert arm_cfg["anchor_mode"] == "epoch3" and arm_cfg["anchor_calib"] is False
    assert arm_cfg["lambda_det_margin_cap"] == 0.0
    assert arm_cfg["use_logit_norm_cap"] is False
    assert model.det_tri_evidence is False and model.det_seg_peak_fusion is False

    # Step 2 (NormalGated PeerCLIP enabled): exact 0 additional trainable params & v11-NormalGated-PeerCLIP tag
    peer_cfg = dict(arm_cfg, use_peer_centering=True)
    model_peer = _build_v10_model(cm, tok, peer_cfg)
    assert model_peer.parameter_breakdown()["total_trainable"] == bd["total_trainable"]
    assert model_peer.get_architecture_config()["arch_version"] == "v11-NormalGated-PeerCLIP"
    for g in range(3):
        assert model.task_heads.seg_proj[g].post_ln_mode is True
        assert model.task_heads.det_proj[g].post_ln_mode is True
        assert isinstance(model.task_heads.seg_proj[g].nl_raw_gate, nn.Parameter)
        assert isinstance(model.task_heads.det_proj[g].nl_raw_gate, nn.Parameter)
        assert model.task_heads.seg_proj[g].nl_act == "tanh"
        assert model.task_heads.det_proj[g].nl_act == "tanh"

    with pytest.raises(ValueError, match="seg_nl_act"):
        SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, seg_nl_act="gelu")
    with pytest.raises(ValueError, match="peer_centering_weight"):
        SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, peer_centering_weight=1.5)
    with pytest.raises(ValueError, match="peer_topk"):
        SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, peer_topk=0)
    with pytest.raises(ValueError, match="peer_excl_radius"):
        SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, peer_excl_radius=-1)
    with pytest.raises(ValueError, match="peer_sim_temp"):
        SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, peer_sim_temp=0.0)


def test_v10_ood_gaussian_neutrality(clip_bundle):
    """2. Post-LN tanh heads guarantee near-zero OOD Gaussian cosine bias across all 3 seg/det stages."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = run_mod.parse_arm_model_kwargs("A5_full")
    model = _build_v10_model(cm, tok, arm_cfg).eval()

    x_ood = torch.randn(4, 128, 1024)
    d_hat = F.normalize(torch.randn(768), dim=-1)
    with torch.no_grad():
        for g in range(3):
            seg_u = F.normalize(
                model.task_heads.seg_proj[g](x_ood, out_ln=model.task_heads.seg_layer_norms[g]),
                dim=-1,
            )
            det_u = F.normalize(
                model.task_heads.det_proj[g](x_ood, out_ln=model.task_heads.det_layer_norms[g]),
                dim=-1,
            )
            seg_mean_cos = abs(float((seg_u @ d_hat).mean().item()))
            det_mean_cos = abs(float((det_u @ d_hat).mean().item()))
            assert seg_mean_cos < 0.10, f"Stage {g} seg OOD bias too large: {seg_mean_cos}"
            assert det_mean_cos < 0.10, f"Stage {g} det OOD bias too large: {det_mean_cos}"


def test_v10_nonlocal_peer_centering_suppression_and_causality(clip_bundle):
    """3. Repeating contours >6 cells apart are suppressed while unique focal anomalies & B=1 causality hold."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = run_mod.parse_arm_model_kwargs("A5_full")
    arm_cfg["use_peer_centering"] = True
    model_v11 = _build_v10_model(cm, tok, arm_cfg).eval()
    mean_cfg = dict(arm_cfg, peer_mode="mean", peer_excl_radius=6, peer_centering_weight=0.70)
    model = _build_v10_model(cm, tok, mean_cfg).eval()

    side = 37
    n_tok = side * side
    basis = torch.linalg.qr(torch.randn(768, 4))[0]
    u_bg, u_contour, u_anom, u_other = [basis[:, i] for i in range(4)]

    # Distant contour patches spaced 7 cells apart (> excl_radius=6) -> 20 repeating patches
    contour_indices = [r * side + c for r in (2, 10, 18, 26, 34) for c in (2, 10, 18, 26)]
    anom_idx = 19 * side + 19  # unique isolated focal anomaly (>6? actually 19 is >1 from 18; use distinct u_anom!)

    u_img0 = u_bg.view(1, 768).repeat(n_tok, 1)
    cos_img0 = torch.zeros(n_tok, dtype=torch.float32)
    for idx in contour_indices:
        u_img0[idx] = u_contour
        cos_img0[idx] = 0.70
    u_img0[anom_idx] = u_anom
    cos_img0[anom_idx] = 0.70

    # Batch item 1 has unrelated patterns to test causal per-image independence
    u_img1 = u_other.view(1, 768).repeat(n_tok, 1)
    cos_img1 = torch.full((n_tok,), 0.45, dtype=torch.float32)

    # Grad test: gradients must flow back cleanly through cos_g
    cos_b1 = cos_img0.unsqueeze(0).clone().requires_grad_(True)
    adj_b1 = model._apply_nonlocal_peer_centering(cos_b1, u_img0.unsqueeze(0))
    adj_b1.sum().backward()
    assert cos_b1.grad is not None and torch.allclose(cos_b1.grad, torch.ones_like(cos_b1))

    with torch.no_grad():
        adj_b1_det = model._apply_nonlocal_peer_centering(cos_img0.unsqueeze(0), u_img0.unsqueeze(0))
        adj_b2 = model._apply_nonlocal_peer_centering(
            torch.stack([cos_img0, cos_img1], dim=0),
            torch.stack([u_img0, u_img1], dim=0),
        )
    assert float((adj_b1_det[0] - adj_b2[0]).abs().max().item()) < 1e-6, "Batch cross-image leak!"

    contour_scores = adj_b1_det[0, contour_indices]
    anom_score = float(adj_b1_det[0, anom_idx].item())
    assert float(contour_scores.mean().item()) < 0.42, f"Contours not suppressed: {contour_scores.mean().item()}"
    assert anom_score > 0.65, f"Unique focal anomaly suppressed unexpectedly: {anom_score}"

    # Tiny-grid fallback guard (N=16 with radius=6): zero admissible peers -> exact 0.0 penalty
    tiny_cos = torch.randn(2, 16)
    tiny_adj = model._apply_nonlocal_peer_centering(tiny_cos, F.normalize(torch.randn(2, 16, 768), dim=-1))
    assert torch.isfinite(tiny_adj).all() and torch.allclose(tiny_adj, tiny_cos)

    # All-sink fallback guard & median isolation: sink tokens never re-admitted and never skew mu_0
    sink_mask_all = torch.ones((1, n_tok), dtype=torch.bool)
    adj_all_sink = model._apply_nonlocal_peer_centering(cos_img0.unsqueeze(0), u_img0.unsqueeze(0), sink_mask=sink_mask_all)
    assert torch.allclose(adj_all_sink, cos_img0.unsqueeze(0))

    cos_with_sink = cos_img0.clone()
    cos_with_sink[0] = 10.0  # outlier sink value must be excluded from mu_0
    sink_one = torch.zeros((1, n_tok), dtype=torch.bool)
    sink_one[0, 0] = True
    adj_sink_excl = model._apply_nonlocal_peer_centering(cos_with_sink.unsqueeze(0), u_img0.unsqueeze(0), sink_mask=sink_one)
    assert float((adj_sink_excl[0, 1:] - adj_b1_det[0, 1:]).abs().max().item()) < 0.05

    # v11 q25_norm_gate: suppresses moderate normal contours while protecting extended 12x12 anomaly blobs
    c_scale = torch.tensor(10.0)
    c_bias = torch.tensor(0.30)  # threshold_centered=True -> sigmoid(scale * (q_peer - bias))
    cos_mod = torch.zeros(n_tok, dtype=torch.float32)
    u_mod = u_bg.view(1, 768).repeat(n_tok, 1)
    mod_contour_idx = [r * side + c for r in range(side) for c in range(side) if r in (0, side - 1) or c in (0, side - 1)]
    for idx in mod_contour_idx:
        u_mod[idx] = u_contour
        cos_mod[idx] = 0.15  # p = sigmoid(10*(0.15 - 0.30)) ~= 0.18 -> norm_gate ~= 0.82 (normal contour)
    blob_indices = [r * side + c for r in range(12, 24) for c in range(12, 24)]  # contiguous 12x12 (> radius=10)
    for idx in blob_indices:
        u_mod[idx] = u_anom
        cos_mod[idx] = 0.70  # p = sigmoid(10*(0.70 - 0.30)) ~= 0.98 -> norm_gate ~= 0.02 (true anomaly protected)
    with torch.no_grad():
        adj_q25 = model_v11._apply_nonlocal_peer_centering(
            cos_mod.unsqueeze(0), u_mod.unsqueeze(0), calib_scale=c_scale, calib_bias=c_bias
        )
    assert torch.isfinite(adj_q25).all()
    assert float(adj_q25[0, mod_contour_idx].mean().item()) < 0.10, "v11 q25_norm_gate failed to suppress normal contours"
    assert float(adj_q25[0, blob_indices].mean().item()) > 0.65, "v11 q25_norm_gate self-subtracted contiguous 12x12 anomaly!"
    adj_q25_all_sink = model_v11._apply_nonlocal_peer_centering(
        cos_mod.unsqueeze(0), u_mod.unsqueeze(0), sink_mask=sink_mask_all, calib_scale=c_scale, calib_bias=c_bias
    )
    assert torch.allclose(adj_q25_all_sink, cos_mod.unsqueeze(0))


def test_v10_include_grayscale_exact_achromatic():
    """4. RandomGrayscaleTransform placed after ColorJitter produces exact R==G==B achromatic tensors."""
    ds = ZSADSourceTrainDataset("VisA", img_size=IMG_SIZE, phys_aug_prob=0.35, include_grayscale=True)
    last_t = ds.transform_x.transforms[-3]
    assert isinstance(last_t, RandomGrayscaleTransform), f"Expected RandomGrayscaleTransform after ColorJitter, got {type(last_t)}"
    # Force p=1.0 temporarily on this instance to verify photometric output is exact R==G==B
    last_t.p = 1.0
    from PIL import Image
    for idx in (0, 5, 10):
        row = ds.meta[idx]
        with Image.open(ds.data_path / row["image_path"]) as im:
            rgb = im.convert("RGB")
            t_photo = ds.transform_x(rgb)
        assert float((t_photo[0] - t_photo[1]).abs().max().item()) < 1e-6
        assert float((t_photo[1] - t_photo[2]).abs().max().item()) < 1e-6

        # Center crop after paired_aug (unaffected by normalized 0.0 border fill) also preserves exact R==G==B
        mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(CLIP_STD, dtype=torch.float32).view(3, 1, 1)
        sample = ds[idx]["image"]
        c = IMG_SIZE // 2
        raw_center = (sample * std + mean)[:, c - 32 : c + 32, c - 32 : c + 32]
        assert float((raw_center[0] - raw_center[1]).abs().max().item()) < 1e-4
        assert float((raw_center[1] - raw_center[2]).abs().max().item()) < 1e-4


def test_v10_evaluate_skip_holdout_cohorts_and_roundtrip(clip_bundle, tmp_path: Path):
    """5. skip_holdout_cohorts skips duplicate spools with identical metrics; v10 Step 2 & v9.2b strict roundtrips."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = run_mod.parse_arm_model_kwargs("A5_full")
    arm_cfg["use_peer_centering"] = True
    model = _build_v10_model(cm, tok, arm_cfg).eval()

    # Tiny synthetic dataset to verify evaluate_dataset(..., skip_holdout_cohorts=True, amp=False)
    fake_items = [
        {
            "image": torch.randn(3, IMG_SIZE, IMG_SIZE),
            "mask": torch.zeros(1, IMG_SIZE, IMG_SIZE),
            "label": 0,
            "class_name": "Brain",
            "file_name": f"norm_{i}.png",
        }
        for i in range(2)
    ] + [
        {
            "image": torch.randn(3, IMG_SIZE, IMG_SIZE),
            "mask": torch.cat([torch.ones(1, 32, IMG_SIZE), torch.zeros(1, IMG_SIZE - 32, IMG_SIZE)], dim=1),
            "label": 1,
            "class_name": "Brain",
            "file_name": f"anom_{i}.png",
        }
        for i in range(2)
    ]

    with patch("src.evaluate.iter_test_datasets_by_class", return_value=[("Brain", fake_items)]), patch(
        "src.evaluate.compute_exploratory_exclusion_sets", return_value=({"norm_0.png"}, {"norm_0.png"})
    ):
        res_full = evaluate_dataset(model, "Brain", source_dataset="VisA", batch_size=2, skip_holdout_cohorts=False)
        res_fast = evaluate_dataset(model, "Brain", source_dataset="VisA", batch_size=2, skip_holdout_cohorts=True)
    assert res_full["confirmatory_holdout"] is not None
    assert res_fast["confirmatory_holdout"] is None
    assert abs(res_full["pixel_auroc"] - res_fast["pixel_auroc"]) < 1e-5
    assert abs(res_full["pixel_ap"] - res_fast["pixel_ap"]) < 1e-5
    assert abs(res_full["image_auroc"] - res_fast["image_auroc"]) < 1e-5

    # v10 checkpoint strict roundtrip + resume validation + zero text-encoder eval calls
    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
    payload = _make_v10_payload(model, arm_cfg)
    ckpt_p = tmp_path / "v10_roundtrip.pth"
    torch.save(payload, ckpt_p)
    with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
        reloaded, _ = load_model_from_checkpoint(ckpt_p, target_dataset="MVTec", device="cpu")
    assert reloaded.get_architecture_config()["arch_version"] == "v11-NormalGated-PeerCLIP"
    assert reloaded.use_peer_centering is True and reloaded.peer_mode == "q25_norm_gate" and reloaded.seg_nl_act == "tanh"

    x_t = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        s0, d0 = model.forward_predict(x_t, dataset_name="VisA", class_names=["candle"], test_mode=True)
        s1, d1 = reloaded.forward_predict(x_t, dataset_name="VisA", class_names=["candle"], test_mode=True)
    assert float((s0 - s1).abs().max().item()) < 1e-6
    assert float((d0 - d1).abs().max().item()) < 1e-6

    arch_cfg = model.get_architecture_config()
    arch_cfg["keep_ratios_eval"] = list(arm_cfg["keep_ratios"])
    validate_resume_contract(
        payload, dataset="VisA", seed=PRIMARY_SEED, arm_name="A5_full",
        code_sha="deadbeef_v10", manifest_sha="cafebabe_v10", arch_cfg=arch_cfg,
        keep_schedule=arm_cfg["keep_schedule"], use_amp=True, amp_dtype="fp16",
        use_tta_distill=False, tta_start_epoch=11, use_hpa_dsr=False,
        use_inter_pmax=False, inter_pmax_lambda=0.25, lambda_text_anchor=0.20,
        anchor_mode=arm_cfg["anchor_mode"], det_class_balance=True,
    )
    for bad_key, bad_val in (
        ("seg_nl_act", "leaky_relu"),
        ("use_peer_centering", False),
        ("peer_mode", "mean"),
        ("peer_centering_weight", 0.25),
        ("peer_topk", 8),
        ("peer_excl_radius", 3),
    ):
        bad_payload = dict(payload)
        bad_payload[bad_key] = bad_val
        with pytest.raises(ValueError, match=bad_key):
            validate_resume_contract(
                bad_payload, dataset="VisA", seed=PRIMARY_SEED, arm_name="A5_full",
                code_sha="deadbeef_v10", manifest_sha="cafebabe_v10", arch_cfg=arch_cfg,
                keep_schedule=arm_cfg["keep_schedule"], use_amp=True, amp_dtype="fp16",
                use_tta_distill=False, tta_start_epoch=11, use_hpa_dsr=False,
                use_inter_pmax=False, inter_pmax_lambda=0.25, lambda_text_anchor=0.20,
                anchor_mode=arm_cfg["anchor_mode"], det_class_balance=True,
            )

    # Backward compatibility: verify v9.2b & v10 checkpoints still load strictly if present locally
    v92b_ckpt = NEXTGEN_ROOT / "outputs" / "stage2_v9_2b_decoupled_dual_ortho" / "adapter_e12.pth"
    if v92b_ckpt.exists():
        with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
            m92b, _ = load_model_from_checkpoint(v92b_ckpt, target_dataset="BTAD", device="cpu")
        assert m92b.use_peer_centering is False
        assert m92b.seg_nl_act == "leaky_relu"

    v10_zip = NEXTGEN_ROOT / "outputs_v10_dual_t4_kaggle.zip"
    if v10_zip.exists():
        import zipfile
        with zipfile.ZipFile(v10_zip) as zf:
            for member, exp_arch, exp_peer in (
                ("v10_clean_core/checkpoints/A5_full_VisA_s0_g3/adapter_e12.pth", "v10-CleanCore", False),
                ("v10_peer_centering/checkpoints/A5_full_VisA_s0_g3/adapter_e12.pth", "v10-Balanced-PeerCLIP", True),
            ):
                if member in zf.namelist():
                    out_ckpt = tmp_path / Path(member).name.replace("adapter", exp_arch)
                    out_ckpt.write_bytes(zf.read(member))
                    with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
                        m10, _ = load_model_from_checkpoint(out_ckpt, target_dataset="MVTec", device="cpu")
                    assert m10.get_architecture_config()["arch_version"] == exp_arch
                    assert m10.use_peer_centering is exp_peer and m10.peer_mode == "mean"


def test_v10_three_step_real_visa_cpu_train(clip_bundle):
    """6. 3-step real-VisA CPU probe with grad_checkpointing=True: epoch1 anchor, squared Dice, 0 CLIP grads."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = clip_bundle
    arm_cfg = run_mod.parse_arm_model_kwargs("A5_full")
    model = _build_v10_model(cm, tok, arm_cfg).train()
    model.precache_dataset_prototypes("VisA", torch.device("cpu"))

    optimizer = build_optimizer(
        model, lr=1e-3, text_lr=1.5e-4, soft_prompt_lr=5e-5,
        calib_lr=arm_cfg["calib_lr"], weight_decay=arm_cfg["weight_decay"],
    )
    anchor = ZeroOriginFamilySafeAnchor(model, rho=0.10)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(PRIMARY_SEED)
    train_ds = ZSADSourceTrainDataset(
        "VisA", img_size=IMG_SIZE, phys_aug_prob=arm_cfg.get("phys_aug_prob", 0.25), include_grayscale=arm_cfg["include_grayscale"]
    )
    det_ce_weight = compute_det_class_balance_weights(train_ds.meta) if arm_cfg["det_class_balance"] else None
    loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0, worker_init_fn=_seed_dataloader_worker, generator=dl_gen)
    model.attn_gateway.set_dfg_beta(0.10)

    cm.set_grad_checkpointing(True)
    try:
        it = iter(loader)
        for step_idx in range(1, 4):
            batch = next(it)
            if step_idx == 2:
                anchor.snapshot_current_as_origin(
                    model, anchor_all_visual=True, epoch=1,
                    anchor_lora_a=arm_cfg["anchor_lora_a"],
                    anchor_text_and_qk=arm_cfg["anchor_text_and_qk"],
                    keep_lora_b_zero_origin=arm_cfg["anchor_keep_lora_b_zero"],
                    anchor_calib=arm_cfg["anchor_calib"],
                )
            stats = train_one_step(
                model, batch, "VisA", optimizer,
                anchor=(anchor if step_idx >= 2 else None),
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
                stage_seg_clean=arm_cfg["stage_seg_clean"],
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
            assert not stats["skipped_nonfinite"]
            assert torch.isfinite(torch.tensor(stats["task_loss"]))
            assert stats["loss_stage_seg"] > 0.0 and stats["loss_bal_bce"] == 0.0
            assert stats["max_effective_anchor_ratio"] <= 0.10 + 1e-6

        det_head_grad = sum(
            float(p.grad.detach().float().abs().sum().item())
            for p in model.task_heads.det_proj.parameters() if p.grad is not None
        )
        det_calib_grad = sum(
            float(p.grad.detach().float().abs().sum().item())
            for p in model.det_logit_calib.parameters() if p.grad is not None
        )
        assert det_head_grad > 0.0 and det_calib_grad > 0.0

        for name, p in model.clipmodel.named_parameters():
            assert p.grad is None, f"Frozen CLIP parameter {name} received gradient!"
    finally:
        cm.set_grad_checkpointing(False)


def test_v10_real_cli_one_step_with_tqdm(tmp_path: Path):
    """7. Real benchmark CLI 1-step train (with tqdm postfix active) saves CleanCore ckpts cleanly."""
    ckpt_dir = tmp_path / "ckpt_cli"
    runs_p = tmp_path / "runs_cli.jsonl"
    cmd = [
        sys.executable,
        str(BENCHMARK_SCRIPTS_DIR / "run_benchmark.py"),
        "--runs_path", str(runs_p),
        "train",
        "--arm_name", "A5_full",
        "--dataset", "VisA",
        "--epochs", "1",
        "--batch_size", "2",
        "--max_steps_per_epoch", "1",
        "--seed", "0",
        "--n_groups", "3",
        "--save_path", str(ckpt_dir),
    ]
    res = subprocess.run(cmd, cwd=str(NEXTGEN_ROOT), capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI 1-step failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    ckpt_e1 = ckpt_dir / "adapter_e01.pth"
    resume_p = ckpt_dir / "resume_latest.pth"
    assert ckpt_e1.exists() and resume_p.exists()
    payload = torch.load(ckpt_e1, map_location="cpu", weights_only=True)
    assert payload["arch_version"] == "v11-CleanCore"
    assert payload["stage_seg_clean"] is True
    assert payload["use_peer_centering"] is False
