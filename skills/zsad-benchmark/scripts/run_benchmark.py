"""Standardized end-to-end ZSAD benchmark runner, CUDA gate & provenance logger."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

NEXTGEN_ROOT = Path(__file__).resolve().parents[3]
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))

from src.clip_backbone import load_frozen_clip
from src.config import (
    native_bf16_supported, configure_cuda_precision,
    CLIP_CKPT_PATH,
    CLIP_SHA256,
    CROSS_INDUSTRIAL_DEV,
    DEFAULT_BG_CLUSTER_MODE,
    DEFAULT_KEEP_RATIOS,
    DEFAULT_N_BG_CLUSTERS,
    E_STAR_DEFAULT,
    IMG_SIZE,
    MEDICAL_6_LOCKED_TEST,
    NUM_THREADS,
    PARAM_REDUCTION_MIN_X,
    PRE_REGISTERED_ABLATION_ARMS,
    PRIMARY_SEED,
    REFERENCE_REPO_ROOT,
    SEEDS,
    seed_everything,
)
from src.data import (
    CLASS_NAMES,
    DATA_PATH,
    DOMAINS,
    assert_dataset_non_placeholder,
    assert_no_source_target_leakage,
    compute_exploratory_exclusion_sets,
    get_stratified_minibatch,
    iter_test_datasets_by_class,
    load_manifest,
)
from src.evaluate import add_eval_overrides, evaluate_dataset, load_model_from_checkpoint
from src.metrics import (
    ExactBinaryAccumulator,
    StreamingPROAccumulator,
    compute_ece,
    compute_exact_ap,
    compute_exact_auroc_ap,
    compute_pixel_score_histograms,
    extract_cluster_id,
)
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules.pillar3_training import apply_tta_view

RUNS_JSONL = NEXTGEN_ROOT / "outputs" / "results" / "runs.jsonl"

_V9_COMMON_FLAGS = [
    "--text_mode", "internal_lora_softprompt",
    "--no-use_vv_seg",
    "--vv_mode", "hybrid19",
    "--image_levels", "8,16,24",
    "--text_levels", "8,10,12",
    "--no-use_tta_distill",
    "--blur_in_train",
    "--no-train_blur_fine_only",
    "--no-prob_space_smoothing",
    "--no-decoder_bounded_gates",
    "--decoder_mid_kernel", "5",
    "--decoder_mid_sigma", "0.9",
    "--unit_axis_seg_head",
    "--ortho_seg_diff",
    "--no-use_seg_prior_bias",
    "--unit_axis_eps_delta", "0.15",
    "--no-smooth_calib_bounds",
    "--seg_calib_init_scale", "10.0",
    "--seg_calib_init_bias", "0.30,0.30,0.40",
    "--seg_calib_min_scale", "2.0",
    "--seg_calib_max_scale", "18.0",
    "--seg_calib_min_bias", "-0.10",
    "--seg_calib_max_bias", "0.75",
    "--seg_calib_threshold_centered",
    "--calib_lr", "3e-3",
    "--unit_axis_det_head",
    "--ortho_det_diff",
    "--det_calib_threshold_centered",
    "--det_calib_init_scale", "5.0",
    "--det_calib_init_bias", "0.08",
    "--det_calib_min_scale", "1.5",
    "--det_calib_max_scale", "8.0",
    "--det_calib_min_bias", "0.02",
    "--det_calib_max_bias", "0.35",
    "--det_gem_beta_max", "0.15",
    "--det_gem_beta_shift", "1.5",
    "--det_seg_attn_tau", "0.0",
    "--no-det_gem_on_seg",
    "--no-det_tri_evidence",
    "--det_tri_weights", "0.35,0.35,0.30",
    "--det_seg_peak_fusion",
    "--det_seg_peak_weight", "0.35",
    "--det_seg_peak_center", "0.5",
    "--det_seg_peak_scale", "3.0",
    "--det_label_smoothing", "0.05",
    "--det_class_balance",
    "--anchor_mode", "epoch3",
    "--anchor_lambda", "0.002",
    "--anchor_lora_a",
    "--anchor_text_and_qk",
    "--no-anchor_keep_lora_b_zero",
    "--no-anchor_calib",
    "--lambda_text_anchor", "0.20",
    "--text_anchor_mode", "carrier_diff",
    "--text_anchor_hinge_diff",
    "--text_cone_margin", "0.78",
    "--text_gram_weight", "0.50",
    "--text_stage_uniform",
    "--hybrid_alpha_max", "0.10",
    "--text_lr", "1.5e-4",
    "--lr_gamma", "0.85",
    "--weight_decay", "1e-4",
    "--use_dcs",
    "--shared_simplex",
    "--no-q_bias",
    "--use_cosine_qk",
    "--center_qk_keys",
    "--norm_before_dfg_fusion",
    "--dw_lora_rank", "16",
    "--dw_lora_alpha", "1.0",
    "--dw_trust_mu", "2.5",
    "--dw_max_w", "0.35",
    "--smooth_dw_gate",
    "--no-dw_use_silu",
    "--no-dw_use_bias",
    "--no-dw_use_id",
    "--head_nl_negative_slope", "0.1",
    "--det_nl_rank", "64",
    "--det_nl_alpha", "64.0",
    "--det_nl_act", "leaky_relu",
    "--head_nl_dropout", "0.0",
    "--zero_head_ln_bias",
    "--smooth_head_gamma_w0",
    "--no-stage_ln_clip_last_only",
    "--no-post_ln_head_mode",
    "--no-seg_stage2_post_ln",
    "--seg_gamma_w0_inits", "0.05,0.05,0.35",
    "--det_gamma_w0_inits", "0.05,0.05,0.40",
    "--seg_gamma_w0_mins", "0.05,0.05,0.25",
    "--det_gamma_w0_mins", "0.05,0.05,0.25",
    "--seg_gamma_w0_maxs", "0.05,0.05,0.50",
    "--det_gamma_w0_maxs", "0.05,0.05,0.60",
    "--nl_gate_max", "0.45",
    "--attn_dim", "64",
    "--scan_dim", "32",
    "--key_rank", "32",
    "--attn_tau", "1.20",
    "--text_adapt_weight", "0.20",
    "--text_trust_mu", "2.5",
    "--text_max_w", "0.35",
    "--det_logit_scale", "2.5",
    "--phys_aug_prob", "0.25",
    "--no-include_grayscale",
    "--use_pos_only_dice",
    "--no-use_squared_dice",
    "--hybrid_squared_fg_dice",
    "--lambda_bal_bce", "0.25",
    "--bal_bce_fg_weight", "0.45",
    "--no-bal_bce_any_fg",
    "--lambda_stage_seg", "0.25",
    "--lambda_stage_det", "0.20",
    "--lambda_det_margin_cap", "0.05",
    "--det_margin_cap", "4.0",
    "--lambda_det_patch_contrast", "0.0",
    "--use_logit_norm_cap",
    "--logit_norm_cap_lambda", "0.35",
    "--logit_norm_cap_norm_cap", "-3.5",
    "--logit_norm_cap_margin_cap", "6.0",
    "--logit_norm_cap_norm_weight", "0.20",
    "--logit_norm_cap_inter_margin", "3.0",
    "--logit_norm_cap_zero_offset",
    "--logit_norm_cap_intra_auc", "0.15",
    "--logit_norm_cap_pos_margin_cap", "6.0",
    "--logit_norm_cap_neg_margin_cap", "8.5",
    "--logit_norm_cap_bg_pos_weight", "0.10",
]
_V9_DENSE_FLAGS = [*_V9_COMMON_FLAGS, "--keep_schedule", "fixed_eval", "--keep_ratios_eval", "1.0,1.0"]
_V9_SPARSE_FLAGS = [*_V9_COMMON_FLAGS, "--keep_schedule", "curriculum", "--keep_ratios_eval", "0.55,0.35"]
_V10_BALANCED_FLAGS = [
    "--text_mode", "internal_lora_softprompt",
    "--no-use_vv_seg",
    "--vv_mode", "hybrid19",
    "--image_levels", "8,16,24",
    "--text_levels", "4,8,12",
    "--no-use_tta_distill",
    "--no-blur_in_train",
    "--no-train_blur_fine_only",
    "--no-prob_space_smoothing",
    "--no-decoder_bounded_gates",
    "--decoder_mid_kernel", "7",
    "--decoder_mid_sigma", "1.15",
    "--unit_axis_seg_head",
    "--ortho_seg_diff",
    "--no-use_seg_prior_bias",
    "--unit_axis_eps_delta", "0.15",
    "--smooth_calib_bounds",
    "--seg_calib_init_scale", "10.0",
    "--seg_calib_init_bias", "0.0",
    "--seg_calib_min_scale", "2.0",
    "--seg_calib_max_scale", "10.5",
    "--seg_calib_min_bias", "-0.10",
    "--seg_calib_max_bias", "0.25",
    "--seg_calib_threshold_centered",
    "--calib_lr", "5e-4",
    "--unit_axis_det_head",
    "--ortho_det_diff",
    "--det_calib_threshold_centered",
    "--det_calib_init_scale", "4.5",
    "--det_calib_init_bias", "0.0",
    "--det_calib_min_scale", "1.5",
    "--det_calib_max_scale", "6.0",
    "--det_calib_min_bias", "-0.10",
    "--det_calib_max_bias", "0.50",
    "--det_gem_beta_max", "0.15",
    "--det_gem_beta_shift", "1.5",
    "--det_seg_attn_tau", "0.0",
    "--no-det_gem_on_seg",
    "--det_tri_evidence",
    "--det_tri_weights", "0.50,0.50,0.00",
    "--no-det_seg_peak_fusion",
    "--det_seg_peak_weight", "0.35",
    "--det_seg_peak_center", "0.5",
    "--det_seg_peak_scale", "3.0",
    "--det_label_smoothing", "0.05",
    "--det_class_balance",
    "--anchor_mode", "epoch1",
    "--anchor_lambda", "0.002",
    "--anchor_lora_a",
    "--anchor_text_and_qk",
    "--no-anchor_keep_lora_b_zero",
    "--anchor_calib",
    "--lambda_text_anchor", "0.20",
    "--text_anchor_mode", "carrier_diff",
    "--text_anchor_hinge_diff",
    "--text_cone_margin", "0.78",
    "--text_gram_weight", "0.50",
    "--text_stage_uniform",
    "--hybrid_alpha_max", "0.10",
    "--text_lr", "1.5e-4",
    "--lr_gamma", "0.85",
    "--weight_decay", "1e-4",
    "--use_dcs",
    "--no-shared_simplex",
    "--no-q_bias",
    "--use_cosine_qk",
    "--center_qk_keys",
    "--norm_before_dfg_fusion",
    "--dw_lora_rank", "16",
    "--dw_lora_alpha", "1.0",
    "--dw_trust_mu", "2.5",
    "--dw_max_w", "0.25",
    "--smooth_dw_gate",
    "--no-dw_use_silu",
    "--no-dw_use_bias",
    "--no-dw_use_id",
    "--head_nl_negative_slope", "0.1",
    "--det_nl_rank", "32",
    "--det_nl_alpha", "32.0",
    "--seg_nl_act", "tanh",
    "--det_nl_act", "tanh",
    "--head_nl_dropout", "0.0",
    "--zero_head_ln_bias",
    "--smooth_head_gamma_w0",
    "--no-stage_ln_clip_last_only",
    "--post_ln_head_mode",
    "--no-seg_stage2_post_ln",
    "--seg_gamma_w0_inits", "0.55,0.65,0.80",
    "--det_gamma_w0_inits", "0.55,0.65,0.80",
    "--seg_gamma_w0_mins", "0.45,0.55,0.65",
    "--det_gamma_w0_mins", "0.45,0.55,0.65",
    "--seg_gamma_w0_maxs", "0.85,0.90,0.95",
    "--det_gamma_w0_maxs", "0.85,0.90,0.95",
    "--nl_gate_max", "0.30",
    "--no-use_peer_centering",
    "--peer_centering_weight", "0.50",
    "--peer_topk", "16",
    "--peer_excl_radius", "6",
    "--peer_sim_thresh", "0.80",
    "--peer_sim_temp", "0.05",
    "--attn_dim", "64",
    "--scan_dim", "32",
    "--key_rank", "32",
    "--attn_tau", "1.20",
    "--text_adapt_weight", "0.20",
    "--text_trust_mu", "2.5",
    "--text_max_w", "0.35",
    "--det_logit_scale", "2.5",
    "--phys_aug_prob", "0.25",
    "--include_grayscale",
    "--no-use_pos_only_dice",
    "--use_squared_dice",
    "--no-hybrid_squared_fg_dice",
    "--lambda_bal_bce", "0.0",
    "--bal_bce_fg_weight", "0.15",
    "--no-bal_bce_any_fg",
    "--lambda_stage_seg", "0.25",
    "--lambda_stage_det", "0.20",
    "--lambda_det_margin_cap", "0.0",
    "--det_margin_cap", "4.0",
    "--lambda_det_patch_contrast", "0.0",
    "--no-use_logit_norm_cap",
    "--logit_norm_cap_lambda", "0.15",
    "--logit_norm_cap_norm_cap", "-1.5",
    "--logit_norm_cap_margin_cap", "6.0",
    "--logit_norm_cap_norm_weight", "0.20",
    "--logit_norm_cap_inter_margin", "3.0",
    "--logit_norm_cap_zero_offset",
    "--logit_norm_cap_intra_auc", "0.15",
    "--logit_norm_cap_pos_margin_cap", "6.0",
    "--logit_norm_cap_neg_margin_cap", "8.5",
    "--logit_norm_cap_bg_pos_weight", "0.10",
    "--keep_schedule", "fixed_eval",
    "--keep_ratios_eval", "1.0,1.0",
]

_V11_BALANCED_FLAGS = [
    "--text_mode", "internal_lora_softprompt",
    "--no-use_vv_seg",
    "--vv_mode", "hybrid19",
    "--image_levels", "8,16,24",
    "--text_levels", "8,10,12",
    "--no-use_tta_distill",
    "--no-blur_in_train",
    "--no-train_blur_fine_only",
    "--no-prob_space_smoothing",
    "--no-decoder_bounded_gates",
    "--decoder_mid_kernel", "5",
    "--decoder_mid_sigma", "0.9",
    "--unit_axis_seg_head",
    "--ortho_seg_diff",
    "--no-use_seg_prior_bias",
    "--unit_axis_eps_delta", "0.15",
    "--smooth_calib_bounds",
    "--seg_calib_init_scale", "10.0",
    "--seg_calib_init_bias", "0.0",
    "--seg_calib_min_scale", "2.0",
    "--seg_calib_max_scale", "13.0",
    "--seg_calib_min_bias", "-0.10",
    "--seg_calib_max_bias", "0.35",
    "--seg_calib_threshold_centered",
    "--calib_lr", "1.5e-3",
    "--unit_axis_det_head",
    "--ortho_det_diff",
    "--det_calib_threshold_centered",
    "--det_calib_init_scale", "6.0",
    "--det_calib_init_bias", "0.0",
    "--det_calib_min_scale", "1.5",
    "--det_calib_max_scale", "12.0",
    "--det_calib_min_bias", "-0.10",
    "--det_calib_max_bias", "0.50",
    "--det_gem_beta_max", "0.65",
    "--det_gem_beta_shift", "0.5",
    "--det_seg_attn_tau", "0.0",
    "--no-det_gem_on_seg",
    "--no-det_tri_evidence",
    "--det_tri_weights", "0.50,0.50,0.00",
    "--no-det_seg_peak_fusion",
    "--det_seg_peak_weight", "0.35",
    "--det_seg_peak_center", "0.5",
    "--det_seg_peak_scale", "3.0",
    "--det_label_smoothing", "0.05",
    "--det_class_balance",
    "--anchor_mode", "epoch3",
    "--anchor_lambda", "0.002",
    "--anchor_lora_a",
    "--anchor_text_and_qk",
    "--no-anchor_keep_lora_b_zero",
    "--no-anchor_calib",
    "--lambda_text_anchor", "0.20",
    "--text_anchor_mode", "carrier_diff",
    "--text_anchor_hinge_diff",
    "--text_cone_margin", "0.78",
    "--text_gram_weight", "0.50",
    "--text_stage_uniform",
    "--hybrid_alpha_max", "0.10",
    "--text_lr", "1.5e-4",
    "--lr_gamma", "0.85",
    "--weight_decay", "1e-4",
    "--use_dcs",
    "--no-shared_simplex",
    "--no-q_bias",
    "--use_cosine_qk",
    "--center_qk_keys",
    "--norm_before_dfg_fusion",
    "--dw_lora_rank", "16",
    "--dw_lora_alpha", "1.0",
    "--dw_trust_mu", "2.5",
    "--dw_max_w", "0.30",
    "--smooth_dw_gate",
    "--no-dw_use_silu",
    "--no-dw_use_bias",
    "--no-dw_use_id",
    "--head_nl_negative_slope", "0.1",
    "--det_nl_rank", "48",
    "--det_nl_alpha", "48.0",
    "--seg_nl_act", "tanh",
    "--det_nl_act", "tanh",
    "--head_nl_dropout", "0.0",
    "--zero_head_ln_bias",
    "--smooth_head_gamma_w0",
    "--no-stage_ln_clip_last_only",
    "--post_ln_head_mode",
    "--no-seg_stage2_post_ln",
    "--seg_gamma_w0_inits", "0.55,0.65,0.80",
    "--det_gamma_w0_inits", "0.55,0.65,0.80",
    "--seg_gamma_w0_mins", "0.45,0.55,0.65",
    "--det_gamma_w0_mins", "0.45,0.55,0.65",
    "--seg_gamma_w0_maxs", "0.85,0.90,0.95",
    "--det_gamma_w0_maxs", "0.85,0.90,0.95",
    "--nl_gate_max", "0.55",
    "--nl_gate_init", "-0.4",
    "--no-use_peer_centering",
    "--peer_centering_weight", "0.50",
    "--peer_topk", "16",
    "--peer_excl_radius", "10",
    "--peer_sim_thresh", "0.80",
    "--peer_sim_temp", "0.05",
    "--peer_mode", "q25_norm_gate",
    "--attn_dim", "64",
    "--scan_dim", "32",
    "--key_rank", "32",
    "--attn_tau", "1.20",
    "--text_adapt_weight", "0.20",
    "--text_trust_mu", "2.5",
    "--text_max_w", "0.35",
    "--det_logit_scale", "2.5",
    "--phys_aug_prob", "0.25",
    "--include_grayscale",
    "--no-use_pos_only_dice",
    "--use_squared_dice",
    "--no-hybrid_squared_fg_dice",
    "--lambda_bal_bce", "0.0",
    "--bal_bce_fg_weight", "0.15",
    "--no-bal_bce_any_fg",
    "--lambda_stage_seg", "0.25",
    "--stage_seg_clean",
    "--lambda_stage_det", "0.20",
    "--lambda_det_margin_cap", "0.0",
    "--det_margin_cap", "4.0",
    "--lambda_det_patch_contrast", "0.0",
    "--no-use_logit_norm_cap",
    "--logit_norm_cap_lambda", "0.15",
    "--logit_norm_cap_norm_cap", "-1.5",
    "--logit_norm_cap_margin_cap", "6.0",
    "--logit_norm_cap_norm_weight", "0.20",
    "--logit_norm_cap_inter_margin", "3.0",
    "--logit_norm_cap_zero_offset",
    "--logit_norm_cap_intra_auc", "0.15",
    "--logit_norm_cap_pos_margin_cap", "6.0",
    "--logit_norm_cap_neg_margin_cap", "8.5",
    "--logit_norm_cap_bg_pos_weight", "0.10",
    "--keep_schedule", "fixed_eval",
    "--keep_ratios_eval", "1.0,1.0",
]

_V12_N2_BALANCED_FLAGS = [
    "--text_mode", "internal_lora_softprompt",
    "--no-use_vv_seg",
    "--vv_mode", "hybrid19",
    "--image_levels", "12,24",
    "--text_levels", "6,12",
    "--no-use_tta_distill",
    "--no-blur_in_train",
    "--no-train_blur_fine_only",
    "--no-prob_space_smoothing",
    "--no-decoder_bounded_gates",
    "--decoder_mode", "stationary_multiscale",
    "--decoder_mid_kernel", "7",
    "--decoder_mid_sigma", "1.15",
    "--dw_lora_rank", "32",
    "--dw_lora_alpha", "1.0",
    "--dw_trust_mu", "2.5",
    "--dw_max_w", "0.25",
    "--smooth_dw_gate",
    "--no-dw_use_silu",
    "--no-dw_use_bias",
    "--no-dw_use_id",
    "--head_nl_rank", "256",
    "--head_nl_alpha", "256.0",
    "--det_nl_rank", "256",
    "--det_nl_alpha", "256.0",
    "--head_nl_negative_slope", "0.1",
    "--seg_nl_act", "tanh",
    "--det_nl_act", "tanh",
    "--head_nl_dropout", "0.0",
    "--zero_head_ln_bias",
    "--smooth_head_gamma_w0",
    "--no-stage_ln_clip_last_only",
    "--post_ln_head_mode",
    "--no-seg_stage2_post_ln",
    "--nl_gate_max", "0.35",
    "--nl_gate_init", "-1.1",
    "--seg_gamma_w0_inits", "0.65,0.80",
    "--det_gamma_w0_inits", "0.65,0.80",
    "--seg_gamma_w0_mins", "0.55,0.65",
    "--det_gamma_w0_mins", "0.55,0.65",
    "--seg_gamma_w0_maxs", "0.90,0.95",
    "--det_gamma_w0_maxs", "0.90,0.95",
    "--attn_dim", "128",
    "--scan_dim", "32",
    "--key_rank", "32",
    "--attn_tau", "1.20",
    "--use_dcs",
    "--no-shared_simplex",
    "--no-q_bias",
    "--use_cosine_qk",
    "--center_qk_keys",
    "--norm_before_dfg_fusion",
    "--unit_axis_seg_head",
    "--ortho_seg_diff",
    "--no-use_seg_prior_bias",
    "--unit_axis_eps_delta", "0.15",
    "--smooth_calib_bounds",
    "--seg_calib_init_scale", "10.0",
    "--seg_calib_init_bias", "0.0",
    "--seg_calib_min_scale", "2.0",
    "--seg_calib_max_scale", "11.5",
    "--seg_calib_min_bias", "-0.10",
    "--seg_calib_max_bias", "0.25",
    "--seg_calib_threshold_centered",
    "--unit_axis_det_head",
    "--ortho_det_diff",
    "--det_calib_threshold_centered",
    "--det_calib_init_scale", "4.5",
    "--det_calib_init_bias", "0.0",
    "--det_calib_min_scale", "1.5",
    "--det_calib_max_scale", "8.0",
    "--det_calib_min_bias", "-0.10",
    "--det_calib_max_bias", "0.50",
    "--det_gem_beta_max", "0.25",
    "--det_gem_beta_shift", "1.2",
    "--det_seg_attn_tau", "0.0",
    "--no-det_gem_on_seg",
    "--no-det_tri_evidence",
    "--det_tri_weights", "0.50,0.50,0.00",
    "--no-det_seg_peak_fusion",
    "--det_seg_peak_weight", "0.35",
    "--det_seg_peak_center", "0.5",
    "--det_seg_peak_scale", "3.0",
    "--det_label_smoothing", "0.05",
    "--det_class_balance",
    "--anchor_mode", "epoch1",
    "--anchor_lambda", "0.002",
    "--anchor_lora_a",
    "--anchor_text_and_qk",
    "--no-anchor_keep_lora_b_zero",
    "--anchor_calib",
    "--calib_lr", "5e-4",
    "--lambda_text_anchor", "0.20",
    "--text_anchor_mode", "carrier_diff",
    "--text_anchor_hinge_diff",
    "--text_cone_margin", "0.78",
    "--text_gram_weight", "0.50",
    "--text_stage_uniform",
    "--hybrid_alpha_max", "0.10",
    "--text_adapt_weight", "0.20",
    "--text_trust_mu", "2.5",
    "--text_max_w", "0.35",
    "--text_lr", "1.5e-4",
    "--lr_gamma", "0.85",
    "--weight_decay", "1e-4",
    "--det_logit_scale", "2.5",
    "--phys_aug_prob", "0.25",
    "--include_grayscale",
    "--no-use_pos_only_dice",
    "--use_squared_dice",
    "--no-hybrid_squared_fg_dice",
    "--lambda_bal_bce", "0.0",
    "--bal_bce_fg_weight", "0.15",
    "--no-bal_bce_any_fg",
    "--lambda_stage_seg", "0.0",
    "--no-stage_seg_clean",
    "--lambda_stage_det", "0.20",
    "--lambda_det_margin_cap", "0.0",
    "--det_margin_cap", "4.0",
    "--lambda_det_patch_contrast", "0.0",
    "--no-use_logit_norm_cap",
    "--logit_norm_cap_lambda", "0.15",
    "--logit_norm_cap_norm_cap", "-1.5",
    "--logit_norm_cap_margin_cap", "6.0",
    "--logit_norm_cap_norm_weight", "0.20",
    "--logit_norm_cap_inter_margin", "3.0",
    "--logit_norm_cap_zero_offset",
    "--logit_norm_cap_intra_auc", "0.15",
    "--logit_norm_cap_pos_margin_cap", "6.0",
    "--logit_norm_cap_neg_margin_cap", "8.5",
    "--logit_norm_cap_bg_pos_weight", "0.10",
    "--keep_schedule", "fixed_eval",
    "--keep_ratios_eval", "1.0,1.0",
    "--no-use_peer_centering",
    "--peer_mode", "q25_norm_gate",
    "--peer_excl_radius", "10",
    "--peer_centering_weight", "0.50",
    "--peer_topk", "16",
    "--peer_sim_thresh", "0.80",
    "--peer_sim_temp", "0.05",
]

ABLATION_ARMS: dict[str, list[str]] = {
    "A1_subspace": ["--text_mode", "cached_stage_align", "--no-use_vv_seg", "--no-use_protocops", "--no-use_tta_distill", "--no-use_hpa_dsr", "--no-use_inter_pmax", "--no-use_squared_dice", "--no-hybrid_squared_fg_dice", "--lambda_bal_bce", "0.0", "--lambda_stage_seg", "0.0", "--lambda_stage_det", "0.0", "--no-use_logit_norm_cap", "--keep_schedule", "fixed_eval", "--keep_ratios_eval", "1.0,1.0", "--decoder_mode", "fixed_7x7", "--no-blur_in_train", "--no-prob_space_smoothing", "--no-decoder_bounded_gates", "--no-unit_axis_seg_head", "--no-ortho_seg_diff", "--no-use_seg_prior_bias", "--no-unit_axis_det_head", "--no-ortho_det_diff", "--no-center_qk_keys", "--no-norm_before_dfg_fusion", "--no-text_anchor_hinge_diff", "--no-propagate_merged_bg", "--n_bg_clusters", "1", "--bg_cluster_mode", "spherical_kmeans", "--anchor_mode", "epoch1", "--anchor_lambda", "0.002", "--no-anchor_lora_a", "--no-anchor_text_and_qk", "--lambda_text_anchor", "0.06", "--text_cone_margin", "0.55", "--text_gram_weight", "0.0", "--no-text_stage_uniform", "--hybrid_alpha_max", "0.20", "--attn_dim", "48", "--scan_dim", "24", "--key_rank", "24", "--attn_tau", "8.0", "--use_dcs", "--no-use_cosine_qk", "--no-shared_simplex", "--no-post_ln_head_mode", "--no-seg_stage2_post_ln", "--dw_trust_mu", "1.0", "--dw_max_w", "1.0", "--no-smooth_dw_gate", "--text_trust_mu", "1.0", "--text_max_w", "1.0", "--text_anchor_mode", "legacy", "--det_logit_scale", "1.0", "--phys_aug_prob", "0.20"],
    "A2_protocops": [*_V9_DENSE_FLAGS, "--use_protocops", "--no-use_hpa_dsr", "--no-use_inter_pmax", "--decoder_mode", "stationary_multiscale"],
    "A3a_sink_sparse_noprop": [*_V9_SPARSE_FLAGS, "--no-use_protocops", "--no-use_hpa_dsr", "--no-use_inter_pmax", "--decoder_mode", "stationary_multiscale", "--no-propagate_merged_bg", "--n_bg_clusters", "4", "--bg_cluster_mode", "spherical_kmeans"],
    "A3_sink_sparse": [*_V9_SPARSE_FLAGS, "--no-use_protocops", "--no-use_hpa_dsr", "--no-use_inter_pmax", "--decoder_mode", "stationary_multiscale", "--propagate_merged_bg", "--n_bg_clusters", "4", "--bg_cluster_mode", "spherical_kmeans"],
    "A4_dual_kernel": [*_V9_DENSE_FLAGS, "--no-use_protocops", "--no-use_hpa_dsr", "--no-use_inter_pmax", "--decoder_mode", "adaptive", "--no-train_blur_fine_only"],
    "A5a_patch_ms": [*_V9_DENSE_FLAGS, "--no-use_protocops", "--no-use_hpa_dsr", "--no-use_inter_pmax", "--decoder_mode", "stationary_multiscale"],
    "A5_full": [*_V12_N2_BALANCED_FLAGS, "--no-use_protocops", "--no-use_hpa_dsr", "--no-use_inter_pmax"],
}
assert tuple(ABLATION_ARMS.keys()) == PRE_REGISTERED_ABLATION_ARMS


def parse_arm_model_kwargs(arm_name: str) -> dict:
    """Parse exact model & training architecture flags for a pre-registered ablation arm."""
    if arm_name not in ABLATION_ARMS:
        raise ValueError(f"Unknown ablation arm_name={arm_name!r}; expected one of {tuple(ABLATION_ARMS.keys())}")
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--text_mode", type=str, default="internal_lora_softprompt")
    p.add_argument("--use_protocops", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--proto_dim", type=int, default=16)
    p.add_argument("--boq_num_queries", type=int, default=0)
    p.add_argument("--use_tta_distill", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use_hpa_dsr", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--hpa_dsr_lambda", type=float, default=0.05)
    p.add_argument("--keep_schedule", type=str, default="fixed_eval")
    p.add_argument("--keep_ratios_eval", type=str, default=f"{DEFAULT_KEEP_RATIOS[0]:.2f},{DEFAULT_KEEP_RATIOS[1]:.2f}")
    p.add_argument("--decoder_mode", type=str, default="stationary_multiscale")
    p.add_argument("--blur_in_train", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--prob_space_smoothing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--decoder_bounded_gates", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--decoder_mid_kernel", type=int, default=7)
    p.add_argument("--decoder_mid_sigma", type=float, default=1.0)
    p.add_argument("--train_blur_fine_only", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--unit_axis_seg_head", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ortho_seg_diff", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use_seg_prior_bias", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--unit_axis_eps_delta", type=float, default=0.15)
    p.add_argument("--smooth_calib_bounds", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--seg_calib_init_scale", type=float, default=10.0)
    p.add_argument("--seg_calib_init_bias", type=str, default="0.25,0.25,0.35")
    p.add_argument("--seg_calib_min_scale", type=float, default=1.0)
    p.add_argument("--seg_calib_max_scale", type=float, default=20.0)
    p.add_argument("--seg_calib_min_bias", type=float, default=-0.30)
    p.add_argument("--seg_calib_max_bias", type=float, default=0.75)
    p.add_argument("--seg_calib_threshold_centered", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--calib_lr", type=float, default=3e-3)
    p.add_argument("--unit_axis_det_head", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ortho_det_diff", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--det_calib_init_scale", type=float, default=4.5)
    p.add_argument("--det_calib_init_bias", type=str, default="0.0")
    p.add_argument("--det_calib_min_scale", type=float, default=1.0)
    p.add_argument("--det_calib_max_scale", type=float, default=10.0)
    p.add_argument("--det_calib_min_bias", type=float, default=-3.0)
    p.add_argument("--det_calib_max_bias", type=float, default=3.0)
    p.add_argument("--det_calib_threshold_centered", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--det_gem_beta_max", type=float, default=0.50)
    p.add_argument("--det_gem_beta_shift", type=float, default=1.5)
    p.add_argument("--det_seg_attn_tau", type=float, default=0.0)
    p.add_argument("--det_gem_on_seg", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--det_tri_evidence", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--det_tri_weights", type=str, default="0.35,0.35,0.30")
    p.add_argument("--det_seg_peak_fusion", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--det_seg_peak_weight", type=float, default=0.35)
    p.add_argument("--det_seg_peak_center", type=float, default=0.5)
    p.add_argument("--det_seg_peak_scale", type=float, default=3.0)
    p.add_argument("--det_label_smoothing", type=float, default=0.05)
    p.add_argument("--det_class_balance", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use_vv_seg", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--vv_mode", type=str, default="hybrid19")
    p.add_argument("--image_levels", type=str, default=None)
    p.add_argument("--text_levels", type=str, default=None)
    p.add_argument("--propagate_merged_bg", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--n_bg_clusters", type=int, default=DEFAULT_N_BG_CLUSTERS)
    p.add_argument("--bg_cluster_mode", type=str, default=DEFAULT_BG_CLUSTER_MODE)
    p.add_argument("--pruning_layers", type=str, default=None)
    p.add_argument("--t0_mode", type=str, default="clip_proj")
    p.add_argument("--mask_sinks_in_sparse_attn", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use_vlad", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--det_logit_scale", type=float, default=2.5)
    p.add_argument("--anchor_mode", type=str, default="epoch3")
    p.add_argument("--anchor_lambda", type=float, default=0.002)
    p.add_argument("--anchor_lora_a", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--anchor_text_and_qk", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--anchor_keep_lora_b_zero", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--anchor_calib", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--lambda_text_anchor", type=float, default=0.25)
    p.add_argument("--text_anchor_mode", type=str, default="carrier_diff")
    p.add_argument("--text_anchor_hinge_diff", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--text_cone_margin", type=float, default=0.78)
    p.add_argument("--text_gram_weight", type=float, default=0.50)
    p.add_argument("--text_stage_uniform", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--hybrid_alpha_max", type=float, default=0.20)
    p.add_argument("--text_lr", type=float, default=1.5e-4)
    p.add_argument("--lr_gamma", type=float, default=0.85)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--use_dcs", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shared_simplex", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--q_bias", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use_cosine_qk", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--center_qk_keys", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--norm_before_dfg_fusion", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dw_lora_rank", type=int, default=16)
    p.add_argument("--dw_lora_alpha", type=float, default=1.0)
    p.add_argument("--dw_trust_mu", type=float, default=2.5)
    p.add_argument("--dw_max_w", type=float, default=0.50)
    p.add_argument("--smooth_dw_gate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dw_use_silu", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--dw_use_bias", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--dw_use_id", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--head_nl_rank", type=int, default=128)
    p.add_argument("--head_nl_alpha", type=float, default=128.0)
    p.add_argument("--head_nl_negative_slope", type=float, default=0.1)
    p.add_argument("--det_nl_rank", type=int, default=64)
    p.add_argument("--det_nl_alpha", type=float, default=64.0)
    p.add_argument("--seg_nl_act", type=str, default="leaky_relu")
    p.add_argument("--det_nl_act", type=str, default="leaky_relu")
    p.add_argument("--head_nl_dropout", type=float, default=0.0)
    p.add_argument("--zero_head_ln_bias", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--smooth_head_gamma_w0", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--stage_ln_clip_last_only", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--post_ln_head_mode", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--seg_stage2_post_ln", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--seg_gamma_w0_inits", type=str, default=None)
    p.add_argument("--det_gamma_w0_inits", type=str, default=None)
    p.add_argument("--seg_gamma_w0_mins", type=str, default=None)
    p.add_argument("--det_gamma_w0_mins", type=str, default=None)
    p.add_argument("--seg_gamma_w0_maxs", type=str, default=None)
    p.add_argument("--det_gamma_w0_maxs", type=str, default=None)
    p.add_argument("--nl_gate_max", type=float, default=0.45)
    p.add_argument("--nl_gate_init", type=float, default=-1.1)
    p.add_argument("--use_peer_centering", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--peer_centering_weight", type=float, default=0.50)
    p.add_argument("--peer_topk", type=int, default=16)
    p.add_argument("--peer_excl_radius", type=int, default=6)
    p.add_argument("--peer_sim_thresh", type=float, default=0.80)
    p.add_argument("--peer_sim_temp", type=float, default=0.05)
    p.add_argument("--peer_mode", type=str, default="mean")
    p.add_argument("--attn_dim", type=int, default=64)
    p.add_argument("--scan_dim", type=int, default=32)
    p.add_argument("--key_rank", type=int, default=32)
    p.add_argument("--attn_tau", type=float, default=0.80)
    p.add_argument("--text_adapt_weight", type=float, default=0.20)
    p.add_argument("--text_trust_mu", type=float, default=2.5)
    p.add_argument("--text_max_w", type=float, default=0.35)
    p.add_argument("--phys_aug_prob", type=float, default=0.25)
    p.add_argument("--include_grayscale", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use_pos_only_dice", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use_squared_dice", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--hybrid_squared_fg_dice", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lambda_bal_bce", type=float, default=0.25)
    p.add_argument("--bal_bce_fg_weight", type=float, default=0.5)
    p.add_argument("--bal_bce_any_fg", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--lambda_stage_seg", type=float, default=0.25)
    p.add_argument("--stage_seg_clean", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--lambda_stage_det", type=float, default=0.20)
    p.add_argument("--lambda_det_margin_cap", type=float, default=0.0)
    p.add_argument("--det_margin_cap", type=float, default=5.0)
    p.add_argument("--lambda_det_patch_contrast", type=float, default=0.0)
    p.add_argument("--use_logit_norm_cap", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--logit_norm_cap_lambda", type=float, default=0.35)
    p.add_argument("--logit_norm_cap_norm_cap", type=float, default=-3.5)
    p.add_argument("--logit_norm_cap_margin_cap", type=float, default=6.0)
    p.add_argument("--logit_norm_cap_norm_weight", type=float, default=0.20)
    p.add_argument("--logit_norm_cap_inter_margin", type=float, default=3.0)
    p.add_argument("--logit_norm_cap_zero_offset", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--logit_norm_cap_intra_auc", type=float, default=0.15)
    p.add_argument("--logit_norm_cap_pos_margin_cap", type=float, default=None)
    p.add_argument("--logit_norm_cap_neg_margin_cap", type=float, default=None)
    p.add_argument("--logit_norm_cap_bg_pos_weight", type=float, default=0.0)
    p.add_argument("--use_inter_pmax", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--inter_pmax_lambda", type=float, default=0.25)
    ns = p.parse_args(ABLATION_ARMS[arm_name])
    kr_parts = [float(x.strip()) for x in ns.keep_ratios_eval.split(",") if x.strip()]
    if len(kr_parts) != 2:
        raise ValueError(f"Invalid keep_ratios_eval in arm {arm_name!r}: {ns.keep_ratios_eval!r}")
    pl_val = None
    if ns.pruning_layers is not None and ns.pruning_layers.strip():
        pl_parts = [int(x.strip()) for x in ns.pruning_layers.split(",") if x.strip()]
        if len(pl_parts) != 2:
            raise ValueError(f"Invalid pruning_layers in arm {arm_name!r}: {ns.pruning_layers!r}")
        pl_val = (pl_parts[0], pl_parts[1])
    img_lvls = [int(x.strip()) for x in ns.image_levels.split(",") if x.strip()] if (ns.image_levels and ns.image_levels.strip()) else None
    txt_lvls = [int(x.strip()) for x in ns.text_levels.split(",") if x.strip()] if (ns.text_levels and ns.text_levels.strip()) else None

    def _parse_opt_floats(raw: str | None) -> tuple[float, ...] | None:
        if raw is None or not raw.strip():
            return None
        vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
        return tuple(vals) if vals else None

    def _parse_scalar_or_floats(raw: str | None) -> float | tuple[float, ...]:
        vals = _parse_opt_floats(raw)
        if vals is None:
            return 0.0
        return float(vals[0]) if len(vals) == 1 else vals

    return {
        "text_mode": str(ns.text_mode),
        "use_vv_seg": bool(ns.use_vv_seg),
        "vv_mode": str(ns.vv_mode),
        "image_levels": img_lvls,
        "text_levels": txt_lvls,
        "keep_ratios": (kr_parts[0], kr_parts[1]),
        "pruning_layers": pl_val,
        "decoder_mode": str(ns.decoder_mode),
        "blur_in_train": bool(ns.blur_in_train),
        "prob_space_smoothing": bool(ns.prob_space_smoothing),
        "decoder_bounded_gates": bool(ns.decoder_bounded_gates),
        "decoder_mid_kernel": int(ns.decoder_mid_kernel),
        "decoder_mid_sigma": float(ns.decoder_mid_sigma),
        "train_blur_fine_only": bool(ns.train_blur_fine_only),
        "unit_axis_seg_head": bool(ns.unit_axis_seg_head),
        "ortho_seg_diff": bool(ns.ortho_seg_diff),
        "use_seg_prior_bias": bool(ns.use_seg_prior_bias),
        "unit_axis_eps_delta": float(ns.unit_axis_eps_delta),
        "smooth_calib_bounds": bool(ns.smooth_calib_bounds),
        "seg_calib_init_scale": float(ns.seg_calib_init_scale),
        "seg_calib_init_bias": _parse_scalar_or_floats(ns.seg_calib_init_bias),
        "seg_calib_min_scale": float(ns.seg_calib_min_scale),
        "seg_calib_max_scale": float(ns.seg_calib_max_scale),
        "seg_calib_min_bias": float(ns.seg_calib_min_bias),
        "seg_calib_max_bias": float(ns.seg_calib_max_bias),
        "seg_calib_threshold_centered": bool(ns.seg_calib_threshold_centered),
        "calib_lr": float(ns.calib_lr),
        "unit_axis_det_head": bool(ns.unit_axis_det_head),
        "ortho_det_diff": bool(ns.ortho_det_diff),
        "det_calib_init_scale": float(ns.det_calib_init_scale),
        "det_calib_init_bias": _parse_scalar_or_floats(ns.det_calib_init_bias),
        "det_calib_min_scale": float(ns.det_calib_min_scale),
        "det_calib_max_scale": float(ns.det_calib_max_scale),
        "det_calib_min_bias": float(ns.det_calib_min_bias),
        "det_calib_max_bias": float(ns.det_calib_max_bias),
        "det_calib_threshold_centered": bool(ns.det_calib_threshold_centered),
        "det_gem_beta_max": float(ns.det_gem_beta_max),
        "det_gem_beta_shift": float(ns.det_gem_beta_shift),
        "det_seg_attn_tau": float(ns.det_seg_attn_tau),
        "det_gem_on_seg": bool(ns.det_gem_on_seg),
        "det_tri_evidence": bool(ns.det_tri_evidence),
        "det_tri_weights": _parse_opt_floats(ns.det_tri_weights) or (0.35, 0.35, 0.30),
        "det_seg_peak_fusion": bool(ns.det_seg_peak_fusion),
        "det_seg_peak_weight": float(ns.det_seg_peak_weight),
        "det_seg_peak_center": float(ns.det_seg_peak_center),
        "det_seg_peak_scale": float(ns.det_seg_peak_scale),
        "det_label_smoothing": float(ns.det_label_smoothing),
        "det_class_balance": bool(ns.det_class_balance),
        "propagate_merged_bg": bool(ns.propagate_merged_bg),
        "n_bg_clusters": int(ns.n_bg_clusters),
        "bg_cluster_mode": str(ns.bg_cluster_mode),
        "t0_mode": str(ns.t0_mode),
        "text_anchor_mode": str(ns.text_anchor_mode),
        "text_anchor_hinge_diff": bool(ns.text_anchor_hinge_diff),
        "text_cone_margin": float(ns.text_cone_margin),
        "text_gram_weight": float(ns.text_gram_weight),
        "text_stage_uniform": bool(ns.text_stage_uniform),
        "hybrid_alpha_max": float(ns.hybrid_alpha_max),
        "use_protocops": bool(ns.use_protocops),
        "proto_dim": int(ns.proto_dim),
        "boq_num_queries": int(ns.boq_num_queries),
        "mask_sinks_in_sparse_attn": bool(ns.mask_sinks_in_sparse_attn),
        "use_vlad": bool(ns.use_vlad),
        "det_logit_scale": float(ns.det_logit_scale),
        "use_dcs": bool(ns.use_dcs),
        "shared_simplex": bool(ns.shared_simplex),
        "q_bias": bool(ns.q_bias),
        "use_cosine_qk": bool(ns.use_cosine_qk),
        "center_qk_keys": bool(ns.center_qk_keys),
        "norm_before_dfg_fusion": bool(ns.norm_before_dfg_fusion),
        "dw_lora_rank": int(ns.dw_lora_rank),
        "dw_lora_alpha": float(ns.dw_lora_alpha),
        "dw_trust_mu": float(ns.dw_trust_mu),
        "dw_max_w": float(ns.dw_max_w),
        "smooth_dw_gate": bool(ns.smooth_dw_gate),
        "dw_use_silu": bool(ns.dw_use_silu),
        "dw_use_bias": bool(ns.dw_use_bias),
        "dw_use_id": bool(ns.dw_use_id),
        "head_nl_rank": ns.head_nl_rank,
        "head_nl_alpha": ns.head_nl_alpha,
        "head_nl_negative_slope": float(ns.head_nl_negative_slope),
        "det_nl_rank": int(ns.det_nl_rank),
        "det_nl_alpha": float(ns.det_nl_alpha),
        "seg_nl_act": str(ns.seg_nl_act),
        "det_nl_act": str(ns.det_nl_act),
        "head_nl_dropout": float(ns.head_nl_dropout),
        "zero_head_ln_bias": bool(ns.zero_head_ln_bias),
        "smooth_head_gamma_w0": bool(ns.smooth_head_gamma_w0),
        "stage_ln_clip_last_only": bool(ns.stage_ln_clip_last_only),
        "post_ln_head_mode": bool(ns.post_ln_head_mode),
        "seg_stage2_post_ln": bool(ns.seg_stage2_post_ln),
        "seg_gamma_w0_inits": _parse_opt_floats(ns.seg_gamma_w0_inits),
        "det_gamma_w0_inits": _parse_opt_floats(ns.det_gamma_w0_inits),
        "seg_gamma_w0_mins": _parse_opt_floats(ns.seg_gamma_w0_mins),
        "det_gamma_w0_mins": _parse_opt_floats(ns.det_gamma_w0_mins),
        "seg_gamma_w0_maxs": _parse_opt_floats(ns.seg_gamma_w0_maxs),
        "det_gamma_w0_maxs": _parse_opt_floats(ns.det_gamma_w0_maxs),
        "nl_gate_max": float(ns.nl_gate_max),
        "nl_gate_init": float(ns.nl_gate_init),
        "use_peer_centering": bool(ns.use_peer_centering),
        "peer_centering_weight": float(ns.peer_centering_weight),
        "peer_topk": int(ns.peer_topk),
        "peer_excl_radius": int(ns.peer_excl_radius),
        "peer_sim_thresh": float(ns.peer_sim_thresh),
        "peer_sim_temp": float(ns.peer_sim_temp),
        "peer_mode": str(ns.peer_mode),
        "attn_dim": int(ns.attn_dim),
        "scan_dim": int(ns.scan_dim),
        "key_rank": int(ns.key_rank),
        "attn_tau": float(ns.attn_tau),
        "text_adapt_weight": float(ns.text_adapt_weight),
        "text_trust_mu": float(ns.text_trust_mu),
        "text_max_w": float(ns.text_max_w),
        "use_tta_distill": bool(ns.use_tta_distill),
        "use_hpa_dsr": bool(ns.use_hpa_dsr),
        "hpa_dsr_lambda": float(ns.hpa_dsr_lambda),
        "use_inter_pmax": bool(ns.use_inter_pmax),
        "inter_pmax_lambda": float(ns.inter_pmax_lambda),
        "include_grayscale": bool(ns.include_grayscale),
        "use_pos_only_dice": bool(ns.use_pos_only_dice),
        "use_squared_dice": bool(ns.use_squared_dice),
        "hybrid_squared_fg_dice": bool(ns.hybrid_squared_fg_dice),
        "lambda_bal_bce": float(ns.lambda_bal_bce),
        "bal_bce_fg_weight": float(ns.bal_bce_fg_weight),
        "bal_bce_any_fg": bool(ns.bal_bce_any_fg),
        "lambda_stage_seg": float(ns.lambda_stage_seg),
        "stage_seg_clean": bool(ns.stage_seg_clean),
        "lambda_stage_det": float(ns.lambda_stage_det),
        "lambda_det_margin_cap": float(ns.lambda_det_margin_cap),
        "det_margin_cap": float(ns.det_margin_cap),
        "lambda_det_patch_contrast": float(ns.lambda_det_patch_contrast),
        "use_logit_norm_cap": bool(ns.use_logit_norm_cap),
        "logit_norm_cap_lambda": float(ns.logit_norm_cap_lambda),
        "logit_norm_cap_norm_cap": float(ns.logit_norm_cap_norm_cap),
        "logit_norm_cap_margin_cap": float(ns.logit_norm_cap_margin_cap),
        "logit_norm_cap_norm_weight": float(ns.logit_norm_cap_norm_weight),
        "logit_norm_cap_inter_margin": float(ns.logit_norm_cap_inter_margin),
        "logit_norm_cap_zero_offset": bool(ns.logit_norm_cap_zero_offset),
        "logit_norm_cap_intra_auc": float(ns.logit_norm_cap_intra_auc),
        "logit_norm_cap_pos_margin_cap": ns.logit_norm_cap_pos_margin_cap,
        "logit_norm_cap_neg_margin_cap": ns.logit_norm_cap_neg_margin_cap,
        "logit_norm_cap_bg_pos_weight": float(ns.logit_norm_cap_bg_pos_weight),
        "anchor_mode": str(ns.anchor_mode),
        "anchor_lambda": float(ns.anchor_lambda),
        "anchor_lora_a": bool(ns.anchor_lora_a),
        "anchor_text_and_qk": bool(ns.anchor_text_and_qk),
        "anchor_keep_lora_b_zero": bool(ns.anchor_keep_lora_b_zero),
        "anchor_calib": bool(ns.anchor_calib),
        "lr_gamma": float(ns.lr_gamma),
        "weight_decay": float(ns.weight_decay),
        "keep_schedule": str(ns.keep_schedule),
    }


def _git_sha(repo_dir: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return None


def _dir_code_sha256(src_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(src_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(p.relative_to(src_dir).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def append_run_record(
    *,
    run_id: str,
    scope: str,
    model_name: str,
    source_dataset: str,
    target_dataset: str,
    seed: int = PRIMARY_SEED,
    num_threads: int = NUM_THREADS,
    epoch: int | str = "N/A",
    score_rule: str = "cls_only",
    metric_thresholds: int | None = None,
    pixel_stride: int = 1,
    cli: str = "",
    metrics: dict,
    notes: str = "",
    status: str = "COMPLETED",
    error: str | None = None,
    checkpoint_path: str | None = None,
    predictions_path: str | None = None,
    runs_path: Path = RUNS_JSONL,
) -> dict:
    record = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "error": error,
        "scope": scope,
        "model_name": model_name,
        "source_dataset": source_dataset,
        "target_dataset": target_dataset,
        "seed": int(seed),
        "num_threads": int(num_threads),
        "epoch": epoch,
        "evaluator_mode": "binned_bug_repro" if metric_thresholds is not None else "benchmark_exact",
        "metric_thresholds": metric_thresholds,
        "pixel_stride": int(pixel_stride),
        "score_rule": score_rule,
        "checkpoint_path": checkpoint_path,
        "predictions_path": predictions_path,
        "reference_repo_git_sha": _git_sha(REFERENCE_REPO_ROOT),
        "nextgen_src_sha256": _dir_code_sha256(NEXTGEN_ROOT / "src"),
        "clip_sha256": CLIP_SHA256,
        "cli": cli,
        "metrics": metrics,
        "notes": notes,
    }
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    with runs_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def _load_completed_run_ids(runs_path: Path) -> set[str]:
    if not runs_path.exists():
        return set()
    done: set[str] = set()
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("status", "COMPLETED") == "COMPLETED":
                done.add(rec["run_id"])
    return done


def _load_failed_run_ids(runs_path: Path) -> set[str]:
    if not runs_path.exists():
        return set()
    failed: set[str] = set()
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("status") == "FAILED":
                failed.add(rec["run_id"])
    return failed


def _count_failed_records(runs_path: Path, run_id: str) -> int:
    if not runs_path.exists():
        return 0
    cnt = 0
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("status") == "FAILED" and rec.get("run_id") == run_id:
                cnt += 1
    return cnt


def run_preflight(datasets: list[str]) -> tuple[bool, dict]:
    report: dict[str, dict] = {}
    ok = True
    try:
        load_frozen_clip(img_size=IMG_SIZE, device="cpu", verify_hash=True)
        clip_ok = True
    except Exception as exc:
        clip_ok = False
        ok = False
        report["__clip__"] = {"ok": False, "error": repr(exc)}
    else:
        report["__clip__"] = {"ok": True, "sha256": CLIP_SHA256}

    for ds in datasets:
        try:
            rows = load_manifest(ds)
            assert_dataset_non_placeholder(ds, rows)
            report[ds] = {"ok": True, "count": len(rows), "dir": str(DATA_PATH[ds])}
        except Exception as exc:
            ok = False
            report[ds] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return ok, {"ok": ok, "clip_ok": clip_ok, "datasets": report}


def _build_ref_baseline_model(ckpt_path: Path, *, mode: str, device: torch.device):
    ref_str = str(REFERENCE_REPO_ROOT)
    if ref_str not in sys.path:
        sys.path.insert(0, ref_str)
    import dataset.info  # noqa: F401
    import model.clip as ref_clip
    from model.adapter import ACDCLIP
    from utils import get_multiple_adapted_text_embedding

    ref_clip._MODEL_CKPT_PATHS["ViT-L-14-336"] = CLIP_CKPT_PATH
    clip_model = ref_clip.create_model(
        model_name="ViT-L-14-336",
        img_size=IMG_SIZE,
        pretrained="openai",
        precision="fp32",
        device=device,
        require_pretrained=True,
    )
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    if mode == "E09":
        model = ACDCLIP(clip_model=clip_model, n_groups=3, dfg_mode="mlp").to(device).eval()
        model.use_hybrid_soft_prompt = False
    else:
        model = ACDCLIP(
            clip_model=clip_model,
            n_groups=3,
            lora_rank=16,
            lora_alpha=2.0,
            conv_lora_rank=8,
            conv_lora_alpha=2.0,
            conv_kernel_size_list=[3, 5],
            dfg_mode="attn",
            dfg_attn_dim=256,
            dfg_attn_tau=8.0,
            use_ss2d_dfg=True,
            dfg_gamma_max=0.2,
            dfg_ss2d_fusion="weight_residual",
            dfg_beta=0.10,
            soft_prompt_ctx_len=4,
        ).to(device).eval()
        if payload.get("use_hybrid_soft_prompt") or payload.get("prompt_mode") == "hybrid":
            model.prompt_mode = "hybrid"
            model.use_hybrid_soft_prompt = True
            model.use_soft_prompt = False
            if "soft_prompt" in payload:
                model.soft_prompt.load_state_dict(payload["soft_prompt"], strict=True)
            model.hybrid_alpha_current = float(payload.get("hybrid_alpha_current", 0.2))
        else:
            model.use_hybrid_soft_prompt = False
        model.dfg_weight_residual_fp32 = bool(payload.get("dfg_weight_residual_fp32", True))
        model.set_dfg_beta(float(payload.get("dfg_beta_current", payload.get("dfg_beta", 0.1))))
    for p in model.clipmodel.parameters():
        p.requires_grad_(False)
    model.image_adapter.load_state_dict(payload["image_adapter"], strict=True)
    model.text_adapter.load_state_dict(payload["text_adapter"], strict=True)
    return model, get_multiple_adapted_text_embedding


def count_ref_trainable_params(model) -> int:
    """Count exact adapter + prompt trainable parameters on ACD-CLIP / ACD-CLIP++ (excluding frozen CLIP)."""
    if not (hasattr(model, "image_adapter") and hasattr(model, "text_adapter")):
        return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    total = (
        sum(p.numel() for p in model.image_adapter.parameters())
        + sum(p.numel() for p in model.text_adapter.parameters())
    )
    if getattr(model, "use_hybrid_soft_prompt", False) or getattr(model, "use_soft_prompt", False):
        soft_prompt = getattr(model, "soft_prompt", None)
        if soft_prompt is not None:
            total += sum(p.numel() for p in soft_prompt.parameters())
    return int(total)


def cmd_cuda_gate(args) -> int:
    seed_everything(PRIMARY_SEED, NUM_THREADS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_cuda_precision(device)
    arm_name = str(getattr(args, "arm_name", "A5_full"))
    arm_cfg = parse_arm_model_kwargs(arm_name)

    max_bs = max(args.batch_sizes)
    ds = get_stratified_minibatch(
        "VisA",
        n_normal=max(2, max_bs // 2),
        n_abnormal=max(2, max_bs - max_bs // 2),
        seed=PRIMARY_SEED,
        img_size=IMG_SIZE,
    )
    batch_full = next(iter(DataLoader(ds, batch_size=min(len(ds), max_bs), shuffle=False)))
    imgs_cpu = batch_full["image"]
    cls_full = list(batch_full["class_name"])

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def _bench(fn, bs: int) -> dict:
        with torch.no_grad():
            for _ in range(args.warmup):
                fn()
        _sync()
        latencies = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        else:
            tracemalloc.start()
        with torch.no_grad():
            for _ in range(args.iters):
                t0 = time.perf_counter()
                fn()
                _sync()
                latencies.append((time.perf_counter() - t0) * 1000.0 / float(bs))
        if device.type == "cuda":
            peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        else:
            _, pb = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = float(pb / (1024.0 ** 2))
        arr = np.asarray(latencies, dtype=np.float64)
        med = float(np.median(arr))
        p95 = float(np.percentile(arr, 95))
        return {
            "ms_per_img_median": med,
            "ms_per_img_p95": p95,
            "fps_median": float(1000.0 / max(med, 1e-9)),
            "peak_mem_mb": peak_mb,
        }

    # Phase A: Measure ACD-CLIP++ (A15) baseline alone, then release VRAM completely
    a15_ckpt = REFERENCE_REPO_ROOT / "checkpoints" / "primary" / "family_safe_A15.pth"
    a15_model, get_text_fn = _build_ref_baseline_model(a15_ckpt, mode="A15", device=device)
    a15_trainable = count_ref_trainable_params(a15_model)
    imgs_full = imgs_cpu.to(device)
    with torch.no_grad():
        a15_text_map = get_text_fn(a15_model, "VisA", device)

    baseline_batches: dict[str, dict] = {}
    for bs in args.batch_sizes:
        x = imgs_full[:bs]
        c_list = cls_full[:bs]
        t_rep = torch.stack([a15_text_map[c] for c in c_list], dim=1)

        def _a15_1view():
            st, dt = a15_model(x)
            sf = torch.stack(st, dim=0)
            df = torch.stack(dt, dim=0)
            _ = torch.stack([torch.matmul(df[g].unsqueeze(1), t_rep[g]).squeeze(1) for g in range(3)], dim=0).mean(dim=0)
            _ = a15_model.vision_text_fusion_gate_seg(sf, t_rep, test_mode=True, domain="Industrial")

        def _a15_4tta():
            views = ("identity", "hflip", "vflip", "hvflip")
            s_acc = []
            for v in views:
                xv = apply_tta_view(x, v)
                st, dt = a15_model(xv)
                sf = torch.stack(st, dim=0)
                df = torch.stack(dt, dim=0)
                _ = torch.stack([torch.matmul(df[g].unsqueeze(1), t_rep[g]).squeeze(1) for g in range(3)], dim=0).mean(dim=0)
                sm = a15_model.vision_text_fusion_gate_seg(sf, t_rep, test_mode=True, domain="Industrial")
                s_acc.append(apply_tta_view(sm.unsqueeze(1), v).squeeze(1))
            _ = torch.stack(s_acc, dim=0).mean(dim=0)

        def _a15_1view_bf16():
            bf16_ok = native_bf16_supported(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16_ok):
                _a15_1view()

        baseline_batches[str(bs)] = {
            "a15_1view": _bench(_a15_1view, bs),
            "a15_1view_bf16": _bench(_a15_1view_bf16, bs),
            "a15_4tta": _bench(_a15_4tta, bs),
        }

    del a15_model, a15_text_map, get_text_fn, imgs_full
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # Phase B: Allocate & measure candidate arm alone so peak_mem_mb reflects isolated single-model VRAM
    clip_m, tok = load_frozen_clip(img_size=IMG_SIZE, device=device)
    cand_model = SparseSubProtoCoPSACDCLIP(
        clip_m,
        tokenizer_fn=tok,
        use_vv_seg=arm_cfg["use_vv_seg"],
        vv_mode=arm_cfg["vv_mode"],
        n_groups=len(arm_cfg["image_levels"]) if arm_cfg["image_levels"] else 3,
        head_nl_rank=arm_cfg.get("head_nl_rank", 128),
        head_nl_alpha=arm_cfg.get("head_nl_alpha", 128.0),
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
        det_nl_rank=arm_cfg.get("det_nl_rank", 64),
        det_nl_alpha=arm_cfg.get("det_nl_alpha", 64.0),
        seg_nl_act=arm_cfg.get("seg_nl_act", "leaky_relu"),
        det_nl_act=arm_cfg.get("det_nl_act", "leaky_relu"),
        head_nl_dropout=arm_cfg.get("head_nl_dropout", 0.0),
        zero_head_ln_bias=arm_cfg.get("zero_head_ln_bias", False),
        smooth_head_gamma_w0=arm_cfg.get("smooth_head_gamma_w0", False),
        stage_ln_clip_last_only=arm_cfg["stage_ln_clip_last_only"],
        post_ln_head_mode=arm_cfg["post_ln_head_mode"],
        seg_stage2_post_ln=arm_cfg["seg_stage2_post_ln"],
        seg_gamma_w0_inits=arm_cfg["seg_gamma_w0_inits"],
        det_gamma_w0_inits=arm_cfg["det_gamma_w0_inits"],
        seg_gamma_w0_mins=arm_cfg["seg_gamma_w0_mins"],
        det_gamma_w0_mins=arm_cfg["det_gamma_w0_mins"],
        seg_gamma_w0_maxs=arm_cfg.get("seg_gamma_w0_maxs"),
        det_gamma_w0_maxs=arm_cfg.get("det_gamma_w0_maxs"),
        nl_gate_max=arm_cfg["nl_gate_max"],
        nl_gate_init=arm_cfg.get("nl_gate_init", -1.1),
        text_mode=arm_cfg["text_mode"],
        text_adapt_weight=arm_cfg["text_adapt_weight"],
        text_trust_mu=arm_cfg["text_trust_mu"],
        text_max_w=arm_cfg["text_max_w"],
        text_anchor_mode=arm_cfg["text_anchor_mode"],
        text_anchor_hinge_diff=arm_cfg.get("text_anchor_hinge_diff", False),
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
        center_qk_keys=arm_cfg.get("center_qk_keys", False),
        norm_before_dfg_fusion=arm_cfg.get("norm_before_dfg_fusion", False),
        pruning_layers=arm_cfg["pruning_layers"],
        keep_ratios=arm_cfg["keep_ratios"],
        decoder_mode=arm_cfg["decoder_mode"],
        blur_in_train=arm_cfg["blur_in_train"],
        prob_space_smoothing=arm_cfg["prob_space_smoothing"],
        decoder_bounded_gates=arm_cfg["decoder_bounded_gates"],
        decoder_mid_kernel=arm_cfg["decoder_mid_kernel"],
        decoder_mid_sigma=arm_cfg["decoder_mid_sigma"],
        train_blur_fine_only=arm_cfg.get("train_blur_fine_only", False),
        unit_axis_seg_head=arm_cfg["unit_axis_seg_head"],
        ortho_seg_diff=arm_cfg["ortho_seg_diff"],
        use_seg_prior_bias=arm_cfg["use_seg_prior_bias"],
        unit_axis_eps_delta=arm_cfg.get("unit_axis_eps_delta", 0.0),
        smooth_calib_bounds=arm_cfg.get("smooth_calib_bounds", False),
        seg_calib_init_scale=arm_cfg["seg_calib_init_scale"],
        seg_calib_init_bias=arm_cfg["seg_calib_init_bias"],
        seg_calib_min_scale=arm_cfg.get("seg_calib_min_scale", 1.0),
        seg_calib_max_scale=arm_cfg["seg_calib_max_scale"],
        seg_calib_min_bias=arm_cfg["seg_calib_min_bias"],
        seg_calib_max_bias=arm_cfg["seg_calib_max_bias"],
        seg_calib_threshold_centered=arm_cfg.get("seg_calib_threshold_centered", False),
        unit_axis_det_head=arm_cfg.get("unit_axis_det_head", False),
        ortho_det_diff=arm_cfg.get("ortho_det_diff", False),
        det_calib_init_scale=arm_cfg.get("det_calib_init_scale", 4.5),
        det_calib_init_bias=arm_cfg.get("det_calib_init_bias", 0.0),
        det_calib_min_scale=arm_cfg.get("det_calib_min_scale", 1.0),
        det_calib_max_scale=arm_cfg.get("det_calib_max_scale", 10.0),
        det_calib_min_bias=arm_cfg.get("det_calib_min_bias", -3.0),
        det_calib_max_bias=arm_cfg.get("det_calib_max_bias", 3.0),
        det_calib_threshold_centered=arm_cfg.get("det_calib_threshold_centered", False),
        det_gem_beta_max=arm_cfg.get("det_gem_beta_max", 0.12),
        det_gem_beta_shift=arm_cfg.get("det_gem_beta_shift", 1.0),
        det_seg_attn_tau=arm_cfg.get("det_seg_attn_tau", 0.0),
        det_gem_on_seg=arm_cfg.get("det_gem_on_seg", False),
        det_tri_evidence=arm_cfg.get("det_tri_evidence", False),
        det_tri_weights=arm_cfg.get("det_tri_weights", (0.35, 0.35, 0.30)),
        det_seg_peak_fusion=arm_cfg.get("det_seg_peak_fusion", False),
        det_seg_peak_weight=arm_cfg.get("det_seg_peak_weight", 0.35),
        det_seg_peak_center=arm_cfg.get("det_seg_peak_center", 0.5),
        det_seg_peak_scale=arm_cfg.get("det_seg_peak_scale", 3.0),
        use_peer_centering=arm_cfg.get("use_peer_centering", False),
        peer_centering_weight=arm_cfg.get("peer_centering_weight", 0.50),
        peer_topk=arm_cfg.get("peer_topk", 16),
        peer_excl_radius=arm_cfg.get("peer_excl_radius", 6),
        peer_sim_thresh=arm_cfg.get("peer_sim_thresh", 0.80),
        peer_sim_temp=arm_cfg.get("peer_sim_temp", 0.05),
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
    ).to(device).eval()
    imgs_full = imgs_cpu.to(device)
    cand_model.precache_dataset_prototypes("VisA", device, class_names=sorted(set(cls_full)))

    cand_trainable = sum(p.numel() for p in cand_model.trainable_parameters())
    param_reduction_x = float(a15_trainable / max(cand_trainable, 1)) if a15_trainable > 0 else float(14_100_000 / max(cand_trainable, 1))

    results = {
        "device": str(device),
        "arm_name": arm_name,
        "arm_config": {
            **arm_cfg,
            "keep_ratios": list(arm_cfg["keep_ratios"]),
            "pruning_layers": list(cand_model.pruning_layers),
        },
        "batch_sizes": [int(b) for b in args.batch_sizes],
        "a15_trainable_params": int(a15_trainable),
        "cand_trainable_params": int(cand_trainable),
        "param_reduction_x": param_reduction_x,
        "batches": {},
    }
    b4_spd_1v: list[float] = []
    b4_spd_1v_bf16: list[float] = []
    b4_spd_4v: list[float] = []
    b4_spd_dense: list[float] = []
    for bs in args.batch_sizes:
        x = imgs_full[:bs]
        c_list = cls_full[:bs]

        def _cand():
            cand_model.forward_predict(x, dataset_name="VisA", class_names=c_list, test_mode=True)

        def _cand_dense():
            cand_model.forward_predict(
                x, dataset_name="VisA", class_names=c_list, test_mode=True, force_dense=True
            )

        m_a15 = baseline_batches[str(bs)]["a15_1view"]
        m_a15_bf16 = baseline_batches[str(bs)]["a15_1view_bf16"]
        m_tta = baseline_batches[str(bs)]["a15_4tta"]
        m_cand = _bench(_cand, bs)
        m_cand_dense = _bench(_cand_dense, bs)
        spd_1v = m_a15["ms_per_img_median"] / max(m_cand["ms_per_img_median"], 1e-9)
        spd_1v_bf16 = m_a15_bf16["ms_per_img_median"] / max(m_cand["ms_per_img_median"], 1e-9)
        spd_4v = m_tta["ms_per_img_median"] / max(m_cand["ms_per_img_median"], 1e-9)
        spd_dense = m_cand_dense["ms_per_img_median"] / max(m_cand["ms_per_img_median"], 1e-9)
        results["batches"][str(bs)] = {
            "a15_1view": m_a15,
            "a15_1view_bf16": m_a15_bf16,
            "a15_4tta": m_tta,
            "candidate": m_cand,
            "candidate_dense": m_cand_dense,
            "speedup_vs_1view": spd_1v,
            "speedup_vs_1view_bf16": spd_1v_bf16,
            "speedup_vs_4tta": spd_4v,
            "speedup_vs_cand_dense": spd_dense,
        }
        if int(bs) >= 4:
            b4_spd_1v.append(spd_1v)
            b4_spd_1v_bf16.append(spd_1v_bf16)
            b4_spd_4v.append(spd_4v)
            b4_spd_dense.append(spd_dense)

    min_spd_1v = min(b4_spd_1v) if b4_spd_1v else 0.0
    min_spd_1v_bf16 = min(b4_spd_1v_bf16) if b4_spd_1v_bf16 else 0.0
    min_spd_4v = min(b4_spd_4v) if b4_spd_4v else 0.0
    min_spd_dense = min(b4_spd_dense) if b4_spd_dense else 0.0
    dense_bf16_regime = bool(
        float(arm_cfg["keep_ratios"][0]) >= 1.0 and float(arm_cfg["keep_ratios"][1]) >= 1.0
    )
    results["dense_bf16_regime"] = dense_bf16_regime
    results["speedup_vs_a15_1view"] = min_spd_1v
    results["speedup_vs_a15_1view_bf16"] = min_spd_1v_bf16
    results["speedup_vs_a15_4tta"] = min_spd_4v
    results["speedup_vs_cand_dense"] = min_spd_dense
    sparse_req_ok = dense_bf16_regime or (min_spd_dense >= 1.25)
    gate_pass = bool(
        device.type == "cuda"
        and len(b4_spd_1v) > 0
        and min_spd_1v >= 1.5
        and min_spd_4v >= 6.0
        and sparse_req_ok
        and param_reduction_x >= float(PARAM_REDUCTION_MIN_X)
    )
    results["gate_pass"] = gate_pass
    status = "COMPLETED" if gate_pass else ("CPU_DIAGNOSTIC" if device.type != "cuda" else "FAILED")
    append_run_record(
        run_id=f"gate_{device.type}_{results['arm_name']}_b{'_'.join(map(str, args.batch_sizes))}",
        scope="CUDA_THROUGHPUT_GATE" if device.type == "cuda" else "CPU_PROTOTYPE_BENCHMARK",
        model_name=results["arm_name"],
        source_dataset="VisA",
        target_dataset="VisA_gate_batch",
        seed=PRIMARY_SEED,
        cli=" ".join(sys.argv),
        metrics=results,
        status=status,
        error=None if gate_pass else f"CUDA throughput gate unmet (device={device.type}, spd1v={min_spd_1v:.3f}, spd4v={min_spd_4v:.3f}, param_red={param_reduction_x:.2f}x)",
        runs_path=args.runs_path,
    )
    print(json.dumps(results, indent=2))
    return 0 if gate_pass else 2


def _default_groups(arm):
    if arm not in ABLATION_ARMS:
        return 3
    levels = parse_arm_model_kwargs(arm)["image_levels"]
    return len(levels) if levels else 3


def cmd_train(args) -> int:
    if args.n_groups is None:
        args.n_groups = 3 if getattr(args, "no_arm_defaults", False) else _default_groups(args.arm_name)
    arm_tag = f"{args.arm_name}_g{args.n_groups}" if int(args.n_groups) != 3 else str(args.arm_name)
    run_id = args.run_id or f"train_{arm_tag}_{args.dataset}_s{args.seed}"
    save_dir = Path(args.save_path)
    arm_flags = (
        list(ABLATION_ARMS[args.arm_name])
        if (not getattr(args, "no_arm_defaults", False) and args.arm_name in ABLATION_ARMS)
        else []
    )
    cmd = (
        [
            sys.executable,
            str(NEXTGEN_ROOT / "src" / "train.py"),
            "--dataset", args.dataset,
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--seed", str(args.seed),
            "--save_path", str(save_dir),
            "--arm_name", arm_tag,
            "--n_groups", str(args.n_groups),
            "--max_steps_per_epoch", str(args.max_steps_per_epoch),
        ]
        + arm_flags
        + list(args.extra_train_args or [])
    )
    t0 = time.perf_counter()
    try:
        subprocess.run(cmd, check=True)
        elapsed = time.perf_counter() - t0
        hist = json.loads((save_dir / "train_history.json").read_text(encoding="utf-8"))
        last_ckpt = str(save_dir / f"adapter_e{args.epochs:02d}.pth")
        append_run_record(
            run_id=run_id,
            scope=args.scope,
            model_name=arm_tag,
            source_dataset=args.dataset,
            target_dataset=args.dataset,
            seed=args.seed,
            epoch=args.epochs,
            cli=" ".join(cmd),
            checkpoint_path=last_ckpt,
            metrics={"elapsed_sec": elapsed, "final_epoch": hist[-1] if hist else {}},
            status="COMPLETED",
            runs_path=args.runs_path,
        )
        return 0
    except Exception as exc:
        append_run_record(
            run_id=run_id,
            scope=args.scope,
            model_name=arm_tag,
            source_dataset=args.dataset,
            target_dataset=args.dataset,
            seed=args.seed,
            epoch=args.epochs,
            cli=" ".join(cmd),
            metrics={"elapsed_sec": time.perf_counter() - t0},
            status="FAILED",
            error=repr(exc),
            runs_path=args.runs_path,
        )
        return 1


def derive_score_rule_from_cls_only_record(
    metrics: dict,
    cls_npz_path: Path,
    out_npz_path: Path,
    *,
    score_rule: str = "hybrid",
) -> tuple[dict, Path]:
    """Derive exact `hybrid` (0.5/0.5) or `industrial` (0.9/0.1) metrics & .npz in 0 GPU seconds."""
    if score_rule not in ("hybrid", "industrial"):
        raise ValueError(f"Unsupported derived score_rule={score_rule!r}")
    with np.load(cls_npz_path, allow_pickle=False) as d:
        if "det_scores" not in d.files or "pmax_scores" not in d.files:
            raise ValueError(f"{cls_npz_path} lacks det_scores/pmax_scores required for 0-GPU derivation")
        if "score_rule" in d.files and str(d["score_rule"].item()) != "cls_only":
            raise ValueError(f"Expected source score_rule='cls_only' in {cls_npz_path}, got {d['score_rule'].item()!r}")
        payload_arrays = {k: d[k] for k in d.files}

    det_arr = payload_arrays["det_scores"].astype(np.float64)
    pmax_arr = payload_arrays["pmax_scores"].astype(np.float64)
    labels = payload_arrays["labels"].astype(np.uint8)
    w_det, w_pm = (0.5, 0.5) if score_rule == "hybrid" else (0.9, 0.1)
    derived_arr = w_det * det_arr + w_pm * pmax_arr

    payload_arrays["score_rule"] = np.array(score_rule)
    payload_arrays["image_scores"] = derived_arr
    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz_path, **payload_arrays)

    out = copy.deepcopy(metrics)
    out["score_rule"] = score_rule
    if "predictions_path" in out:
        out["predictions_path"] = str(out_npz_path)

    cls_list = [str(x) for x in payload_arrays["class_names"].tolist()]
    cls_arr = np.asarray(cls_list)
    unique_classes = list(dict.fromkeys(cls_list))
    ia_vals: list[float] = []
    ip_vals: list[float] = []
    ece_vals: list[float] = []
    per_class = out.get("per_class")
    for cls_name in unique_classes:
        m_c = cls_arr == cls_name
        y_c = labels[m_c]
        s_c = derived_arr[m_c]
        if 0 < int(y_c.sum()) < int(y_c.size):
            c_auc, c_ap = compute_exact_auroc_ap(s_c, y_c)
            c_ece = compute_ece(s_c, y_c)
            c_auc_pct = float(c_auc * 100.0)
            c_ap_pct = float(c_ap * 100.0)
            ia_vals.append(c_auc_pct)
            ip_vals.append(c_ap_pct)
            ece_vals.append(float(c_ece))
        else:
            c_auc_pct = c_ap_pct = c_ece = None
        if isinstance(per_class, dict) and cls_name in per_class:
            per_class[cls_name]["image_auroc"] = c_auc_pct
            per_class[cls_name]["image_ap"] = c_ap_pct
            per_class[cls_name]["image_ece"] = c_ece

    macro_auc = None if not ia_vals else float(np.mean(ia_vals))
    macro_ap = None if not ip_vals else float(np.mean(ip_vals))
    macro_ece = None if not ece_vals else float(np.mean(ece_vals))
    out["image_auroc"] = macro_auc
    out["image_ap"] = macro_ap
    if "image_ece" in out:
        out["image_ece"] = macro_ece
    if "macro_image_auroc" in out:
        out["macro_image_auroc"] = macro_auc
    if "macro_image_ap" in out:
        out["macro_image_ap"] = macro_ap
    if "macro_image_ece" in out:
        out["macro_image_ece"] = macro_ece

    if any(k in out for k in ("pooled_image_auroc", "pooled_image_ap", "pooled_image_ece")):
        if 0 < int(labels.sum()) < int(labels.size):
            p_auc, p_ap = compute_exact_auroc_ap(derived_arr, labels)
            p_ece = compute_ece(derived_arr, labels)
            if "pooled_image_auroc" in out:
                out["pooled_image_auroc"] = float(p_auc * 100.0)
            if "pooled_image_ap" in out:
                out["pooled_image_ap"] = float(p_ap * 100.0)
            if "pooled_image_ece" in out:
                out["pooled_image_ece"] = float(p_ece)
        else:
            for k in ("pooled_image_auroc", "pooled_image_ap", "pooled_image_ece"):
                if k in out:
                    out[k] = None

    for cohort_key, flag_key in (
        ("image_exclusion_sensitivity", "is_exploratory"),
        ("cluster_disjoint_holdout", "is_cluster_or_neardup_exploratory"),
    ):
        sub = out.get(cohort_key)
        if isinstance(sub, dict) and flag_key in payload_arrays:
            keep = ~payload_arrays[flag_key].astype(bool)
            if keep.any():
                y_h = labels[keep]
                s_h = derived_arr[keep]
                if 0 < int(y_h.sum()) < int(y_h.size):
                    h_auc, h_ap = compute_exact_auroc_ap(s_h, y_h)
                    sub["image_auroc"] = float(h_auc * 100.0)
                    sub["image_ap"] = float(h_ap * 100.0)
                    if "image_ece" in sub:
                        sub["image_ece"] = float(compute_ece(s_h, y_h))
                else:
                    sub["image_auroc"] = None
                    sub["image_ap"] = None
                    if "image_ece" in sub:
                        sub["image_ece"] = None
    if "confirmatory_holdout" in out and "cluster_disjoint_holdout" in out:
        out["confirmatory_holdout"] = copy.deepcopy(out["cluster_disjoint_holdout"])
    return out, out_npz_path


def derive_hybrid_from_cls_only_record(
    metrics: dict,
    cls_npz_path: Path,
    hybrid_npz_path: Path,
) -> tuple[dict, Path]:
    """Derive exact `hybrid` (0.5*det + 0.5*pmax) metrics and .npz from `cls_only` in 0 GPU seconds."""
    return derive_score_rule_from_cls_only_record(metrics, cls_npz_path, hybrid_npz_path, score_rule="hybrid")


def cmd_eval(args) -> int:
    seed_everything(args.seed, NUM_THREADS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    overrides = dict(
        eval_decoder_mode=getattr(args, "eval_decoder_mode", "ckpt"),
        also_eval_domain_agnostic=getattr(args, "also_eval_domain_agnostic", False),
        override_peer_centering=getattr(args, "override_peer_centering", None),
        override_peer_mode=getattr(args, "override_peer_mode", None),
    )
    suffix = ""
    if overrides["eval_decoder_mode"] != "ckpt":
        suffix += "_" + overrides["eval_decoder_mode"]
    if overrides["override_peer_centering"] is not None:
        suffix += "_peer_on" if overrides["override_peer_centering"] else "_peer_off"
    if overrides["override_peer_mode"]:
        suffix += "_" + overrides["override_peer_mode"]
    if overrides["also_eval_domain_agnostic"]:
        suffix += "_dual"
    fallback_src = args.source_dataset or "UNKNOWN"
    run_id = args.run_id or f"eval_{args.arm_name}_{fallback_src}_to_{args.target_dataset}_s{args.seed}_{args.score_rule}"
    run_id += suffix
    try:
        model, payload = load_model_from_checkpoint(
            Path(args.checkpoint),
            target_dataset=args.target_dataset,
            cli_source_dataset=args.source_dataset,
            device=device,
        )
        run_id = (
            args.run_id
            or f"eval_{payload.get('arm_name', args.arm_name)}_{payload['source_dataset']}_to_{args.target_dataset}_s{int(payload.get('seed', args.seed))}_{args.score_rule}"
        )
        run_id += suffix
        pred_path = Path(args.predictions_dir) / f"{run_id}.npz"
        metrics = evaluate_dataset(
            model,
            args.target_dataset,
            source_dataset=str(payload["source_dataset"]),
            batch_size=args.batch_size,
            score_rule=args.score_rule,
            keep_ratios=tuple(payload.get("keep_ratios_eval", DEFAULT_KEEP_RATIOS)),
            num_workers=int(getattr(args, "num_workers", 0)),
            save_predictions_path=pred_path,
            eval_decoder_mode=overrides["eval_decoder_mode"],
            also_eval_domain_agnostic=overrides["also_eval_domain_agnostic"],
            override_peer_centering=overrides["override_peer_centering"],
            override_peer_mode=overrides["override_peer_mode"],
            amp=bool(getattr(args, "eval_amp", False)),
            amp_dtype=str(getattr(args, "eval_amp_dtype", "fp16")),
            skip_holdout_cohorts=bool(getattr(args, "skip_holdout_cohorts", False)),
        )
        variants = [(run_id, pred_path, metrics)]
        if "domain_agnostic" in metrics:
            alternate = metrics.pop("domain_agnostic")
            variants.append((run_id + "_domain_agnostic", Path(alternate["predictions_path"]), alternate))
        for run_id, pred_path, metrics in variants:
            append_run_record(
                run_id=run_id,
                scope=args.scope,
                model_name=str(payload.get("arm_name", args.arm_name)),
                source_dataset=str(payload["source_dataset"]),
                target_dataset=args.target_dataset,
                seed=int(payload.get("seed", args.seed)),
                epoch=int(payload["epoch"]),
                score_rule=args.score_rule,
                cli=" ".join(sys.argv),
                checkpoint_path=str(args.checkpoint),
                predictions_path=str(pred_path),
                metrics=metrics,
                status="COMPLETED",
                runs_path=args.runs_path,
            )
            if getattr(args, "also_emit_hybrid", False) and args.score_rule == "cls_only":
                hyb_run_id = (
                    run_id[:-len("_cls_only")] + "_hybrid"
                    if run_id.endswith("_cls_only")
                    else f"{run_id}_hybrid"
                )
                hyb_pred_path = Path(args.predictions_dir) / f"{hyb_run_id}.npz"
                hyb_metrics, hyb_pred_path = derive_score_rule_from_cls_only_record(
                    metrics, pred_path, hyb_pred_path, score_rule="hybrid"
                )
                append_run_record(
                    run_id=hyb_run_id,
                    scope=args.scope,
                    model_name=str(payload.get("arm_name", args.arm_name)),
                    source_dataset=str(payload["source_dataset"]),
                    target_dataset=args.target_dataset,
                    seed=int(payload.get("seed", args.seed)),
                    epoch=int(payload["epoch"]),
                    score_rule="hybrid",
                    cli=" ".join(sys.argv),
                    checkpoint_path=str(args.checkpoint),
                    predictions_path=str(hyb_pred_path),
                    metrics=hyb_metrics,
                    notes="derived_exact_from_cls_only_0gpu",
                    status="COMPLETED",
                    runs_path=args.runs_path,
                )
            if getattr(args, "also_emit_industrial", False) and args.score_rule == "cls_only":
                ind_run_id = (
                    run_id[:-len("_cls_only")] + "_industrial"
                    if run_id.endswith("_cls_only")
                    else f"{run_id}_industrial"
                )
                ind_pred_path = Path(args.predictions_dir) / f"{ind_run_id}.npz"
                ind_metrics, ind_pred_path = derive_score_rule_from_cls_only_record(
                    metrics, pred_path, ind_pred_path, score_rule="industrial"
                )
                append_run_record(
                    run_id=ind_run_id,
                    scope=args.scope,
                    model_name=str(payload.get("arm_name", args.arm_name)),
                    source_dataset=str(payload["source_dataset"]),
                    target_dataset=args.target_dataset,
                    seed=int(payload.get("seed", args.seed)),
                    epoch=int(payload["epoch"]),
                    score_rule="industrial",
                    cli=" ".join(sys.argv),
                    checkpoint_path=str(args.checkpoint),
                    predictions_path=str(ind_pred_path),
                    metrics=ind_metrics,
                    notes="derived_exact_from_cls_only_0gpu",
                    status="COMPLETED",
                    runs_path=args.runs_path,
                )
            print(json.dumps(metrics, indent=2))
        return 0
    except Exception as exc:
        append_run_record(
            run_id=run_id,
            scope=args.scope,
            model_name=args.arm_name,
            source_dataset=args.source_dataset or "UNKNOWN",
            target_dataset=args.target_dataset,
            seed=args.seed,
            score_rule=args.score_rule,
            cli=" ".join(sys.argv),
            checkpoint_path=str(args.checkpoint),
            metrics={},
            status="FAILED",
            error=f"{type(exc).__name__}: {exc}",
            runs_path=args.runs_path,
        )
        raise


def cmd_baseline_eval(args) -> int:
    """Evaluate local ACD-CLIP (E09) or ACD-CLIP++ (A15) 1-view/4-view using IDENTICAL disk-spooled exact evaluator."""
    seed_everything(args.seed, NUM_THREADS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode = "E09" if args.baseline == "E09" else "A15"
    ckpt = (
        Path(args.checkpoint)
        if getattr(args, "checkpoint", None) is not None
        else (
            REFERENCE_REPO_ROOT / "checkpoints" / "baseline" / "acd_clip_local_e09.pth"
            if mode == "E09"
            else REFERENCE_REPO_ROOT / "checkpoints" / "primary" / "family_safe_A15.pth"
        )
    )
    src_ds = str(getattr(args, "source_dataset", "VisA"))
    if getattr(args, "checkpoint", None) is None and src_ds != "VisA":
        raise ValueError(
            f"Default reference checkpoints (family_safe_A15.pth / acd_clip_local_e09.pth) were trained on 'VisA' "
            f"and cannot be used with source_dataset={src_ds!r}. Pass an explicit --checkpoint trained on {src_ds!r}."
        )
    eval_workers = int(getattr(args, "num_workers", 0))
    assert_no_source_target_leakage(src_ds, args.target_dataset)
    model, get_text_fn = _build_ref_baseline_model(ckpt, mode=mode, device=device)
    with torch.no_grad():
        text_map = get_text_fn(model, args.target_dataset, device)

    run_id = args.run_id or f"base_{mode}_{'4tta' if args.tta_4view else '1view'}_{src_ds}_to_{args.target_dataset}_s{args.seed}_{args.score_rule}"
    pred_path = Path(args.predictions_dir) / f"{run_id}.npz"
    exploratory_set, cluster_or_nd_set = compute_exploratory_exclusion_sets(args.target_dataset)
    has_holdout = len(exploratory_set) > 0
    single_class = len(CLASS_NAMES[args.target_dataset]) == 1

    spool_root = Path(tempfile.mkdtemp(prefix=f"base_{args.target_dataset}_"))
    pooled_bin = ExactBinaryAccumulator(spool_root / "pooled_bin")
    pooled_pro = StreamingPROAccumulator(spool_root / "pooled_pro")
    img_excl_bin = ExactBinaryAccumulator(spool_root / "img_excl_bin", allow_undefined=True) if has_holdout else None
    img_excl_pro = StreamingPROAccumulator(spool_root / "img_excl_pro") if has_holdout else None
    clust_excl_bin = ExactBinaryAccumulator(spool_root / "clust_excl_bin", allow_undefined=True) if has_holdout else None
    clust_excl_pro = StreamingPROAccumulator(spool_root / "clust_excl_pro") if has_holdout else None

    all_labels: list[int] = []
    all_det: list[float] = []
    all_pmax: list[float] = []
    all_img_ap: list[float] = []
    all_pos_hists: list[np.ndarray] = []
    all_neg_hists: list[np.ndarray] = []
    all_ids: list[str] = []
    all_cls: list[str] = []
    all_clusters: list[str] = []
    all_is_exploratory: list[bool] = []
    all_is_cluster_or_nd: list[bool] = []
    per_class: dict[str, dict] = {}
    views = ("identity", "hflip", "vflip", "hvflip") if args.tta_4view else ("identity",)
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            for cls_name, ds in iter_test_datasets_by_class(args.target_dataset, img_size=IMG_SIZE):
                cls_bin = pooled_bin if single_class else ExactBinaryAccumulator(spool_root / f"cls_{cls_name}_bin")
                cls_pro = pooled_pro if single_class else StreamingPROAccumulator(spool_root / f"cls_{cls_name}_pro")
                cls_lbls: list[int] = []
                cls_sc: list[float] = []
                t_cls = text_map[cls_name].unsqueeze(1)
                try:
                    for batch in DataLoader(
                        ds,
                        batch_size=args.batch_size,
                        shuffle=False,
                        num_workers=eval_workers,
                        pin_memory=(device.type == "cuda"),
                    ):
                        imgs = batch["image"].to(device)
                        bsz = imgs.shape[0]
                        t_rep = t_cls.repeat(1, bsz, 1, 1)
                        view_seg = []
                        view_det_logits = []
                        for v in views:
                            st, dt = model(apply_tta_view(imgs, v))
                            sf = torch.stack(st, dim=0)
                            df = torch.stack(dt, dim=0)
                            c_log = torch.stack([torch.matmul(df[g].unsqueeze(1), t_rep[g]).squeeze(1) for g in range(3)], dim=0).mean(dim=0)
                            sm = model.vision_text_fusion_gate_seg(sf, t_rep, test_mode=True, domain=DOMAINS[args.target_dataset])
                            view_seg.append(apply_tta_view(sm.unsqueeze(1), v).squeeze(1))
                            view_det_logits.append(c_log.float())
                        seg_np = torch.stack(view_seg, dim=0).mean(dim=0).float().cpu().numpy().astype(np.float32)
                        mean_det_logits = torch.stack(view_det_logits, dim=0).mean(dim=0)
                        det_np = F.softmax(mean_det_logits, dim=1)[:, 1].cpu().numpy().astype(np.float32)
                        mask_np = (batch["mask"][:, 0].numpy() > 0).astype(np.uint8)
                        lbl_np = batch["label"].numpy().astype(np.uint8)
                        pmax_np = seg_np.reshape(bsz, -1).max(axis=1)
                        if args.score_rule == "hybrid":
                            sc_np = 0.5 * det_np + 0.5 * pmax_np
                        elif args.score_rule == "industrial":
                            sc_np = 0.9 * det_np + 0.1 * pmax_np
                        else:
                            sc_np = det_np

                        pooled_bin.update(seg_np, mask_np)
                        pooled_pro.update(seg_np, mask_np)
                        if not single_class:
                            cls_bin.update(seg_np, mask_np)
                            cls_pro.update(seg_np, mask_np)

                        fnames = list(batch["file_name"])
                        for i in range(bsz):
                            fn = fnames[i]
                            is_exp = fn in exploratory_set
                            is_cl_exp = fn in cluster_or_nd_set
                            if has_holdout:
                                if not is_exp:
                                    img_excl_bin.update(seg_np[i:i + 1], mask_np[i:i + 1])
                                    img_excl_pro.update(seg_np[i:i + 1], mask_np[i:i + 1])
                                if not is_cl_exp:
                                    clust_excl_bin.update(seg_np[i:i + 1], mask_np[i:i + 1])
                                    clust_excl_pro.update(seg_np[i:i + 1], mask_np[i:i + 1])
                            cls_lbls.append(int(lbl_np[i]))
                            cls_sc.append(float(sc_np[i]))
                            all_labels.append(int(lbl_np[i]))
                            all_det.append(float(det_np[i]))
                            all_pmax.append(float(pmax_np[i]))
                            all_ids.append(fn)
                            all_cls.append(cls_name)
                            all_clusters.append(extract_cluster_id(args.target_dataset, fn, cls_name))
                            all_is_exploratory.append(is_exp)
                            all_is_cluster_or_nd.append(is_cl_exp)
                            m_i = mask_np[i]
                            ph_i, nh_i = compute_pixel_score_histograms(seg_np[i], m_i)
                            all_pos_hists.append(ph_i)
                            all_neg_hists.append(nh_i)
                            if 0 < int(m_i.sum()) < m_i.size:
                                px_ap_i = compute_exact_ap(seg_np[i], m_i, metric_thresholds=None, pixel_stride=1)
                                all_img_ap.append(float(px_ap_i * 100.0))
                            else:
                                all_img_ap.append(float("nan"))
                    ca, cp = cls_bin.compute()
                    cpr = cls_pro.compute()
                    cl_a = np.asarray(cls_lbls, dtype=np.uint8)
                    cs_a = np.asarray(cls_sc, dtype=np.float64)
                    if 0 < int(cl_a.sum()) < int(cl_a.size):
                        cia, cip = compute_exact_auroc_ap(cs_a, cl_a)
                        ce = compute_ece(cs_a, cl_a)
                    else:
                        cia = cip = ce = None
                    per_class[cls_name] = {
                        "n_images": int(cl_a.size),
                        "pixel_auroc": float(ca * 100.0),
                        "pixel_ap": float(cp * 100.0),
                        "pro": float(cpr * 100.0),
                        "image_auroc": None if cia is None else float(cia * 100.0),
                        "image_ap": None if cip is None else float(cip * 100.0),
                        "image_ece": ce,
                    }
                finally:
                    if not single_class:
                        cls_bin.cleanup()
                        cls_pro.cleanup()

        elapsed = time.perf_counter() - t0
        if single_class and per_class:
            only_cls = next(iter(per_class.values()))
            pa, pp, ppr = only_cls["pixel_auroc"] / 100.0, only_cls["pixel_ap"] / 100.0, only_cls["pro"] / 100.0
        else:
            pa, pp = pooled_bin.compute()
            ppr = pooled_pro.compute()
        lbl_arr = np.asarray(all_labels, dtype=np.uint8)
        det_arr = np.asarray(all_det, dtype=np.float64)
        pmax_arr = np.asarray(all_pmax, dtype=np.float64)
        if args.score_rule == "hybrid":
            sc_arr = 0.5 * det_arr + 0.5 * pmax_arr
        elif args.score_rule == "industrial":
            sc_arr = 0.9 * det_arr + 0.1 * pmax_arr
        else:
            sc_arr = det_arr
        if 0 < int(lbl_arr.sum()) < int(lbl_arr.size):
            pooled_ia, pooled_ip = compute_exact_auroc_ap(sc_arr, lbl_arr)
            pooled_ece = compute_ece(sc_arr, lbl_arr)
        else:
            pooled_ia = pooled_ip = pooled_ece = None
        vals = list(per_class.values())
        macro_auc = float(np.mean([v["pixel_auroc"] for v in vals]))
        macro_ap = float(np.mean([v["pixel_ap"] for v in vals]))
        macro_pro = float(np.mean([v["pro"] for v in vals]))
        ia_v = [v["image_auroc"] for v in vals if v["image_auroc"] is not None]
        ip_v = [v["image_ap"] for v in vals if v["image_ap"] is not None]
        ece_v = [v["image_ece"] for v in vals if v["image_ece"] is not None]
        macro_img_auc = None if not ia_v else float(np.mean(ia_v))
        macro_img_ap = None if not ip_v else float(np.mean(ip_v))
        macro_ece = None if not ece_v else float(np.mean(ece_v))

        def _base_cohort(bin_acc, pro_acc, flags_list):
            if not has_holdout or bin_acc is None or pro_acc is None:
                return None
            keep_mask = ~np.asarray(flags_list, dtype=bool)
            if not keep_mask.any():
                return {"n_images": 0, "excluded_exploratory_count": int((~keep_mask).sum()), "pixel_auroc": None, "pixel_ap": None, "pro": None, "image_auroc": None, "image_ap": None, "image_ece": None}
            ha, hp = bin_acc.compute()
            hpr = pro_acc.compute()
            hl = lbl_arr[keep_mask]
            hs = sc_arr[keep_mask]
            if 0 < int(hl.sum()) < int(hl.size):
                hia, hip = compute_exact_auroc_ap(hs, hl)
                hece = compute_ece(hs, hl)
            else:
                hia = hip = hece = None
            return {
                "n_images": int(keep_mask.sum()),
                "excluded_exploratory_count": int((~keep_mask).sum()),
                "pixel_auroc": None if ha is None else float(ha * 100.0),
                "pixel_ap": None if hp is None else float(hp * 100.0),
                "pro": float(hpr * 100.0),
                "image_auroc": None if hia is None else float(hia * 100.0),
                "image_ap": None if hip is None else float(hip * 100.0),
                "image_ece": hece,
            }

        img_excl_m = _base_cohort(img_excl_bin, img_excl_pro, all_is_exploratory)
        clust_excl_m = _base_cohort(clust_excl_bin, clust_excl_pro, all_is_cluster_or_nd)

        metrics = {
            "target_dataset": args.target_dataset,
            "source_dataset": src_ds,
            "evaluator_mode": "benchmark_exact",
            "n_images": int(lbl_arr.size),
            "n_classes": len(per_class),
            "score_rule": args.score_rule,
            "pixel_auroc": macro_auc,
            "pixel_ap": macro_ap,
            "pro": macro_pro,
            "image_auroc": macro_img_auc,
            "image_ap": macro_img_ap,
            "image_ece": macro_ece,
            "macro_pixel_auroc": macro_auc,
            "macro_pixel_ap": macro_ap,
            "macro_pro": macro_pro,
            "macro_image_auroc": macro_img_auc,
            "macro_image_ap": macro_img_ap,
            "macro_image_ece": macro_ece,
            "pooled_pixel_auroc": float(pa * 100.0),
            "pooled_pixel_ap": float(pp * 100.0),
            "pooled_pro": float(ppr * 100.0),
            "pooled_image_auroc": None if pooled_ia is None else float(pooled_ia * 100.0),
            "pooled_image_ap": None if pooled_ip is None else float(pooled_ip * 100.0),
            "pooled_image_ece": pooled_ece,
            "image_exclusion_sensitivity": img_excl_m,
            "cluster_disjoint_holdout": clust_excl_m,
            "confirmatory_holdout": clust_excl_m,
            "per_class": per_class,
            "elapsed_sec": elapsed,
        }
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            pred_path,
            target_dataset=np.array(args.target_dataset),
            source_dataset=np.array(src_ds),
            score_rule=np.array(args.score_rule),
            image_ids=np.asarray(all_ids),
            class_names=np.asarray(all_cls),
            cluster_ids=np.asarray(all_clusters),
            labels=lbl_arr,
            det_scores=det_arr,
            pmax_scores=pmax_arr,
            image_scores=sc_arr,
            per_image_pixel_ap=np.asarray(all_img_ap, dtype=np.float64),
            pixel_pos_hist=np.stack(all_pos_hists, axis=0).astype(np.int32),
            pixel_neg_hist=np.stack(all_neg_hists, axis=0).astype(np.int32),
            is_exploratory=np.asarray(all_is_exploratory, dtype=bool),
            is_cluster_or_neardup_exploratory=np.asarray(all_is_cluster_or_nd, dtype=bool),
        )
        append_run_record(
            run_id=run_id,
            scope=args.scope,
            model_name=f"{mode}_{'4TTA' if args.tta_4view else '1View'}",
            source_dataset=src_ds,
            target_dataset=args.target_dataset,
            seed=args.seed,
            epoch=9 if mode == "E09" else 15,
            score_rule=args.score_rule,
            cli=" ".join(sys.argv),
            predictions_path=str(pred_path),
            metrics=metrics,
            runs_path=args.runs_path,
        )
        if getattr(args, "also_emit_hybrid", False) and args.score_rule == "cls_only":
            hyb_run_id = (
                run_id[:-len("_cls_only")] + "_hybrid"
                if run_id.endswith("_cls_only")
                else f"{run_id}_hybrid"
            )
            hyb_pred_path = Path(args.predictions_dir) / f"{hyb_run_id}.npz"
            hyb_metrics, hyb_pred_path = derive_score_rule_from_cls_only_record(
                metrics, pred_path, hyb_pred_path, score_rule="hybrid"
            )
            append_run_record(
                run_id=hyb_run_id,
                scope=args.scope,
                model_name=f"{mode}_{'4TTA' if args.tta_4view else '1View'}",
                source_dataset=src_ds,
                target_dataset=args.target_dataset,
                seed=args.seed,
                epoch=9 if mode == "E09" else 15,
                score_rule="hybrid",
                cli=" ".join(sys.argv),
                predictions_path=str(hyb_pred_path),
                metrics=hyb_metrics,
                notes="derived_exact_from_cls_only_0gpu",
                runs_path=args.runs_path,
            )
        if getattr(args, "also_emit_industrial", False) and args.score_rule == "cls_only":
            ind_run_id = (
                run_id[:-len("_cls_only")] + "_industrial"
                if run_id.endswith("_cls_only")
                else f"{run_id}_industrial"
            )
            ind_pred_path = Path(args.predictions_dir) / f"{ind_run_id}.npz"
            ind_metrics, ind_pred_path = derive_score_rule_from_cls_only_record(
                metrics, pred_path, ind_pred_path, score_rule="industrial"
            )
            append_run_record(
                run_id=ind_run_id,
                scope=args.scope,
                model_name=f"{mode}_{'4TTA' if args.tta_4view else '1View'}",
                source_dataset=src_ds,
                target_dataset=args.target_dataset,
                seed=args.seed,
                epoch=9 if mode == "E09" else 15,
                score_rule="industrial",
                cli=" ".join(sys.argv),
                predictions_path=str(ind_pred_path),
                metrics=ind_metrics,
                notes="derived_exact_from_cls_only_0gpu",
                status="COMPLETED",
                runs_path=args.runs_path,
            )
        print(json.dumps(metrics, indent=2))
        return 0
    finally:
        pooled_bin.cleanup()
        pooled_pro.cleanup()
        if img_excl_bin is not None:
            img_excl_bin.cleanup()
        if img_excl_pro is not None:
            img_excl_pro.cleanup()
        if clust_excl_bin is not None:
            clust_excl_bin.cleanup()
        if clust_excl_pro is not None:
            clust_excl_pro.cleanup()
        shutil.rmtree(spool_root, ignore_errors=True)


def cmd_run_suite(args) -> int:
    completed = _load_completed_run_ids(args.runs_path)
    targets = list(args.targets) if args.targets else [CROSS_INDUSTRIAL_DEV[args.source]]
    failed_runs: list[str] = []
    runtime_train_flags: list[str] = []
    if getattr(args, "amp", False):
        runtime_train_flags.extend(["--amp", "--amp_dtype", str(getattr(args, "amp_dtype", "bf16"))])
    if getattr(args, "grad_checkpointing", False):
        runtime_train_flags.append("--grad_checkpointing")
    num_workers = int(getattr(args, "num_workers", 0))
    if num_workers > 0:
        runtime_train_flags.extend(["--num_workers", str(num_workers)])
    eval_bs = int(getattr(args, "eval_batch_size", None) or args.batch_size)
    for seed in args.seeds:
        for arm in args.arms:
            if arm not in ABLATION_ARMS:
                raise ValueError(f"Unknown ablation arm {arm!r}; valid={list(ABLATION_ARMS)}")
            groups = getattr(args, "n_groups", None) or _default_groups(arm)
            arm_tag = f"{arm}_g{groups}" if groups != 3 else arm
            save_dir = Path(args.work_dir) / f"{arm_tag}_{args.source}_s{seed}"
            t_run_id = f"train_{arm_tag}_{args.source}_s{seed}"
            train_ok = True
            if t_run_id not in completed:
                tr_args = argparse.Namespace(
                    run_id=t_run_id,
                    arm_name=arm,
                    dataset=args.source,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    seed=seed,
                    save_path=save_dir,
                    n_groups=groups,
                    max_steps_per_epoch=args.max_steps_per_epoch,
                    extra_train_args=runtime_train_flags,
                    scope="CROSS_INDUSTRIAL_DEV",
                    runs_path=args.runs_path,
                )
                try:
                    rc = int(cmd_train(tr_args))
                except Exception as exc:
                    rc = 1
                    append_run_record(
                        run_id=t_run_id,
                        scope="CROSS_INDUSTRIAL_DEV",
                        model_name=arm,
                        source_dataset=args.source,
                        target_dataset=args.source,
                        seed=seed,
                        epoch=args.epochs,
                        cli="cmd_run_suite",
                        metrics={},
                        status="FAILED",
                        error=f"{type(exc).__name__}: {exc}",
                        runs_path=args.runs_path,
                    )
                if rc != 0:
                    train_ok = False
                    failed_runs.append(t_run_id)
                    if args.fail_fast:
                        return 1
            if not train_ok:
                continue

            ckpt_p = save_dir / f"adapter_e{args.epochs:02d}.pth"
            for tgt in targets:
                scope = "LOCKED_TARGET_EVAL" if tgt in MEDICAL_6_LOCKED_TEST else "CROSS_INDUSTRIAL_DEV"
                e_run_id = f"eval_{arm_tag}_{args.source}_to_{tgt}_s{seed}_{args.score_rule}"
                if e_run_id in completed:
                    continue
                ev_args = argparse.Namespace(
                    run_id=e_run_id,
                    arm_name=arm,
                    checkpoint=ckpt_p,
                    source_dataset=args.source,
                    target_dataset=tgt,
                    batch_size=eval_bs,
                    num_workers=num_workers,
                    score_rule=args.score_rule,
                    seed=seed,
                    predictions_dir=Path(args.work_dir) / "predictions",
                    scope=scope,
                    runs_path=args.runs_path,
                )
                before_failed_cnt = _count_failed_records(args.runs_path, e_run_id)
                try:
                    ev_rc = cmd_eval(ev_args)
                    ev_rc_int = 0 if ev_rc is None else int(ev_rc)
                except Exception as exc:
                    ev_rc_int = 1
                    if _count_failed_records(args.runs_path, e_run_id) == before_failed_cnt:
                        append_run_record(
                            run_id=e_run_id,
                            scope=scope,
                            model_name=arm,
                            source_dataset=args.source,
                            target_dataset=tgt,
                            seed=seed,
                            score_rule=args.score_rule,
                            cli="cmd_run_suite",
                            checkpoint_path=str(ckpt_p),
                            metrics={},
                            status="FAILED",
                            error=f"{type(exc).__name__}: {exc}",
                            runs_path=args.runs_path,
                        )
                if ev_rc_int != 0:
                    failed_runs.append(e_run_id)
                    if args.fail_fast:
                        return 1
    return 1 if failed_runs else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ZSAD benchmark runner, CUDA gate, and provenance ledger.")
    parser.add_argument("--list", action="store_true", help="Print run_ids recorded in runs.jsonl")
    parser.add_argument("--runs_path", type=Path, default=RUNS_JSONL)
    sub = parser.add_subparsers(dest="cmd")

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--datasets", nargs="+", default=["VisA", "Brain", "Liver", "Retina"])

    p_gate = sub.add_parser("cuda-gate")
    p_gate.add_argument("--arm_name", type=str, default="A5_full")
    p_gate.add_argument("--batch_sizes", type=int, nargs="+", default=[4, 8])
    p_gate.add_argument("--warmup", type=int, default=2)
    p_gate.add_argument("--iters", type=int, default=6)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--run_id", type=str, default=None)
    p_tr.add_argument("--arm_name", type=str, default="A5_full")
    p_tr.add_argument("--dataset", type=str, default="VisA")
    p_tr.add_argument("--epochs", type=int, default=12)
    p_tr.add_argument("--batch_size", type=int, default=6)
    p_tr.add_argument("--seed", type=int, default=PRIMARY_SEED)
    p_tr.add_argument("--save_path", type=Path, required=True)
    p_tr.add_argument("--n_groups", type=int, default=None)
    p_tr.add_argument("--max_steps_per_epoch", type=int, default=0)
    p_tr.add_argument("--scope", type=str, default="CROSS_INDUSTRIAL_DEV")
    p_tr.add_argument("--no_arm_defaults", action="store_true")
    p_tr.add_argument("--extra_train_args", nargs=argparse.REMAINDER, default=[])

    p_ev = sub.add_parser("eval")
    add_eval_overrides(p_ev)
    p_ev.add_argument("--run_id", type=str, default=None)
    p_ev.add_argument("--arm_name", type=str, default="A5_full")
    p_ev.add_argument("--checkpoint", type=Path, required=True)
    p_ev.add_argument("--source_dataset", type=str, default=None)
    p_ev.add_argument("--target_dataset", type=str, required=True)
    p_ev.add_argument("--batch_size", type=int, default=8)
    p_ev.add_argument("--num_workers", type=int, default=0)
    p_ev.add_argument("--score_rule", type=str, default="cls_only", choices=["cls_only", "hybrid", "industrial"])
    p_ev.add_argument("--also_emit_hybrid", action="store_true")
    p_ev.add_argument("--also_emit_industrial", action="store_true")
    p_ev.add_argument("--seed", type=int, default=PRIMARY_SEED)
    p_ev.add_argument("--predictions_dir", type=Path, default=NEXTGEN_ROOT / "outputs" / "predictions")
    p_ev.add_argument("--scope", type=str, default="CROSS_INDUSTRIAL_DEV")
    p_ev.add_argument("--eval_amp", action="store_true")
    p_ev.add_argument("--eval_amp_dtype", type=str, default="fp16", choices=["fp16", "bf16"])
    p_ev.add_argument("--skip_holdout_cohorts", action="store_true")

    p_base = sub.add_parser("baseline-eval")
    p_base.add_argument("--run_id", type=str, default=None)
    p_base.add_argument("--baseline", type=str, default="A15", choices=["E09", "A15"])
    p_base.add_argument("--checkpoint", type=Path, default=None)
    p_base.add_argument("--source_dataset", type=str, default="VisA")
    p_base.add_argument("--tta_4view", action="store_true")
    p_base.add_argument("--target_dataset", type=str, required=True)
    p_base.add_argument("--batch_size", type=int, default=8)
    p_base.add_argument("--num_workers", type=int, default=0)
    p_base.add_argument("--score_rule", type=str, default="cls_only", choices=["cls_only", "hybrid", "industrial"])
    p_base.add_argument("--also_emit_hybrid", action="store_true")
    p_base.add_argument("--also_emit_industrial", action="store_true")
    p_base.add_argument("--seed", type=int, default=PRIMARY_SEED)
    p_base.add_argument("--predictions_dir", type=Path, default=NEXTGEN_ROOT / "outputs" / "predictions")
    p_base.add_argument("--scope", type=str, default="CROSS_INDUSTRIAL_DEV")

    p_suite = sub.add_parser("run-suite")
    p_suite.add_argument("--source", type=str, default="VisA")
    p_suite.add_argument("--targets", nargs="+", default=None)
    p_suite.add_argument("--arms", nargs="+", default=list(ABLATION_ARMS))
    p_suite.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p_suite.add_argument("--epochs", type=int, default=12)
    p_suite.add_argument("--batch_size", type=int, default=6)
    p_suite.add_argument("--eval_batch_size", type=int, default=None)
    p_suite.add_argument("--n_groups", type=int, default=None, choices=[2, 3, 4, 6])
    p_suite.add_argument("--amp", action="store_true")
    p_suite.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    p_suite.add_argument("--grad_checkpointing", action="store_true")
    p_suite.add_argument("--num_workers", type=int, default=0)
    p_suite.add_argument("--max_steps_per_epoch", type=int, default=0)
    p_suite.add_argument("--score_rule", type=str, default="cls_only")
    p_suite.add_argument("--work_dir", type=Path, default=NEXTGEN_ROOT / "outputs" / "suite")
    p_suite.add_argument("--fail_fast", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.list or args.cmd is None:
        if not args.runs_path.exists():
            print("No runs recorded yet.")
        else:
            for line in args.runs_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    print(f"{rec['run_id']} | {rec.get('status', 'COMPLETED')} | {rec['scope']} | {rec['model_name']} | {rec['target_dataset']}")
        return 0
    if args.cmd == "preflight":
        ok, rep = run_preflight(list(args.datasets))
        print(json.dumps(rep, indent=2))
        return 0 if ok else 2
    if args.cmd == "cuda-gate":
        return cmd_cuda_gate(args)
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "eval":
        return cmd_eval(args)
    if args.cmd == "baseline-eval":
        return cmd_baseline_eval(args)
    if args.cmd == "run-suite":
        return cmd_run_suite(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
