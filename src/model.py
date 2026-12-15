"""v8.4b-DualVV: 0-Param Dual-Path V-V Surgery + Calibrated Dense-ViT Architecture."""

from __future__ import annotations

import contextlib
import math
from typing import Iterable, Mapping

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import (
    native_bf16_supported,
    DEFAULT_BG_CLUSTER_MODE,
    DEFAULT_KEEP_RATIOS,
    DEFAULT_N_BG_CLUSTERS,
    DEFAULT_PRUNING_LAYERS,
    IMG_SIZE,
    NUM_PATCHES,
    PATCH_GRID,
    SINK_EXTREME_NORM_RATIO,
    SINK_MAX_COS_INCOHERENCE,
    SINK_MAX_COUNT,
    SINK_MAX_NBR_COS_INCOHERENCE,
    SINK_NEIGHBOR_RATIO_THRESHOLD,
    SINK_RATIO_THRESHOLD,
)
from .data import CLASS_NAMES, get_prompt_sentences, get_real_name
from .modules import (
    AddWeight,
    CompactAttentionGateway,
    DWRepConvLoRA,
    DualCLIPAnchoredTaskHeads,
    InternalTextAdapter,
    LiteProtoCoPS,
    ScaleAdaptiveDualKernelDecoder,
    StageTextAligner,
    build_proportional_attn_mask_batched,
    compute_normal_bank_vlad_residual,
    compute_prop2_variance_scores,
    compute_soft_dustbin_weights,
    dustbin_cleaned_dual_gem_det_logits,
    extract_stage1_prototypes,
    forward_resblock_fp32_attn,
    gather_tokens_with_bg_clusters,
    identify_norm_sink_tokens,
    inpaint_sink_tokens_3x3,
    propagate_merged_bg_delta,
    scatter_carry_forward_grid,
    score_patches_for_pruning,
)
from .modules.sink_safe_pruning import _compute_sink_v7_geometry, select_keep_indices, select_sinks_from_geometry


class VPRDomainGates(nn.Module):
    """VPR domain-gap gate scalars (Positive Centered-GeM p & beta + optional VLAD gamma)."""

    def __init__(self, n_groups: int = 3, use_vlad: bool = False):
        super().__init__()
        self.use_vlad = bool(use_vlad)
        if self.use_vlad:
            self.vlad_raw_gamma = nn.Parameter(torch.zeros(int(n_groups)))
        else:
            self.vlad_raw_gamma = None
        self.gem_raw_p = nn.Parameter(torch.zeros(int(n_groups)))
        self.gem_raw_beta = nn.Parameter(torch.zeros(int(n_groups)))


class UnitAxisSegLogitCalibrator(nn.Module):
    """Per-stage learnable temperature & background prior bias over normalized diff axes."""

    def __init__(
        self,
        n_groups: int = 3,
        init_scale: float = 5.0,
        init_bias: float | tuple[float, ...] | list[float] = 1.0,
        max_scale: float = 20.0,
        min_bias: float = -1.0,
        max_bias: float = 4.0,
        threshold_centered: bool = False,
        smooth_bounds: bool = False,
        min_scale: float = 1.0,
    ):
        super().__init__()
        if float(init_scale) <= 0.0:
            raise ValueError(f"init_scale must be positive, got {init_scale}")
        if float(min_scale) < 0.5:
            raise ValueError(f"min_scale must be >= 0.5, got {min_scale}")
        if float(max_scale) < float(min_scale):
            raise ValueError(f"max_scale ({max_scale}) must be >= min_scale ({min_scale})")
        if bool(smooth_bounds) and float(max_scale) <= float(min_scale):
            raise ValueError(f"smooth_bounds requires max_scale ({max_scale}) > min_scale ({min_scale})")
        if float(min_bias) > float(max_bias):
            raise ValueError(f"min_bias ({min_bias}) must be <= max_bias ({max_bias})")
        self.init_scale = float(init_scale)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.min_bias = float(min_bias)
        self.max_bias = float(max_bias)
        self.threshold_centered = bool(threshold_centered)
        self.smooth_bounds = bool(smooth_bounds)
        clamped_init_scale = min(max(self.init_scale, self.min_scale), self.max_scale)
        if self.smooth_bounds:
            p_s = min(max((clamped_init_scale - self.min_scale) / (self.max_scale - self.min_scale), 1e-4), 1.0 - 1e-4)
            self.log_scale = nn.Parameter(torch.full((int(n_groups),), math.log(p_s / (1.0 - p_s))))
        else:
            self.log_scale = nn.Parameter(torch.full((int(n_groups),), math.log(clamped_init_scale)))
        if isinstance(init_bias, (tuple, list)):
            if len(init_bias) != int(n_groups):
                raise ValueError(f"Expected {n_groups} init_bias values, got {len(init_bias)}")
            bias_vals = [min(max(float(b), self.min_bias), self.max_bias) for b in init_bias]
            self.init_bias: float | tuple[float, ...] = tuple(float(b) for b in init_bias)
            if self.smooth_bounds and self.max_bias > self.min_bias:
                raw_b = [
                    math.log(
                        min(max((b - self.min_bias) / (self.max_bias - self.min_bias), 1e-4), 1.0 - 1e-4)
                        / (1.0 - min(max((b - self.min_bias) / (self.max_bias - self.min_bias), 1e-4), 1.0 - 1e-4))
                    )
                    for b in bias_vals
                ]
                self.bias = nn.Parameter(torch.tensor(raw_b, dtype=torch.float32))
            else:
                self.bias = nn.Parameter(torch.tensor(bias_vals, dtype=torch.float32))
        else:
            self.init_bias = float(init_bias)
            clamped_init_bias = min(max(self.init_bias, self.min_bias), self.max_bias)
            if self.smooth_bounds and self.max_bias > self.min_bias:
                p_b = min(
                    max((clamped_init_bias - self.min_bias) / (self.max_bias - self.min_bias), 1e-4),
                    1.0 - 1e-4,
                )
                self.bias = nn.Parameter(torch.full((int(n_groups),), math.log(p_b / (1.0 - p_b))))
            else:
                self.bias = nn.Parameter(torch.full((int(n_groups),), clamped_init_bias))

    def scale_and_bias(self, stage_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.smooth_bounds:
            scale = self.min_scale + (self.max_scale - self.min_scale) * torch.sigmoid(self.log_scale[stage_idx].float())
            if self.max_bias > self.min_bias:
                bias = self.min_bias + (self.max_bias - self.min_bias) * torch.sigmoid(self.bias[stage_idx].float())
            else:
                bias = self.bias[stage_idx].float().clamp(self.min_bias, self.max_bias)
            return scale, bias
        scale = torch.exp(self.log_scale[stage_idx].float()).clamp(self.min_scale, self.max_scale)
        bias = self.bias[stage_idx].float().clamp(self.min_bias, self.max_bias)
        return scale, bias


class SparseSubProtoCoPSACDCLIP(nn.Module):
    """Unified DenseCalib Dual-Path V-V ZSAD architecture (~1.68M-2.14M trainable params)."""

    _ADAPTER_SUBMODULES = (
        "dw_adapters",
        "m_i_w",
        "task_heads",
        "seg_logit_calib",
        "det_logit_calib",
        "det_tri_cls_calib",
        "seg_prior_bias",
        "internal_text",
        "text_aligner",
        "attn_gateway",
        "ssdf_gates",
        "lite_protocops",
        "decoder",
        "vpr_gates",
    )

    def __init__(
        self,
        clip_model: nn.Module,
        tokenizer_fn=None,
        *,
        arch_version: str | None = None,
        n_groups: int = 3,
        image_adapt_weight: float | tuple[float, ...] | list[float] = (0.20, 0.20, 0.15),
        dw_lora_rank: int = 16,
        dw_lora_alpha: float = 1.0,
        dw_trust_mu: float = 2.5,
        dw_max_w: float = 0.25,
        smooth_dw_gate: bool = True,
        dw_groups: int = 1,
        dw_use_silu: bool = False,
        dw_use_bias: bool = False,
        dw_use_id: bool = False,
        head_rank: int = 32,
        head_alpha: float = 32.0,
        head_nl_rank: int = 128,
        head_nl_alpha: float = 128.0,
        det_nl_rank: int | None = 64,
        det_nl_alpha: float | None = None,
        head_nl_negative_slope: float = 0.1,
        stage_ln_clip_last_only: bool = False,
        gamma_w0_inits: tuple[float, ...] | None = None,
        seg_gamma_w0_inits: tuple[float, ...] | None = None,
        det_gamma_w0_inits: tuple[float, ...] | None = None,
        seg_gamma_w0_mins: tuple[float, ...] | list[float] | None = None,
        det_gamma_w0_mins: tuple[float, ...] | list[float] | None = None,
        seg_gamma_w0_maxs: tuple[float, ...] | list[float] | None = None,
        det_gamma_w0_maxs: tuple[float, ...] | list[float] | None = None,
        post_ln_head_mode: bool = False,
        ssdf: bool = False,
        seg_stage2_post_ln: bool = True,
        nl_gate_max: float = 0.45,
        nl_gate_init: float = -1.1,
        text_mode: str = "internal_lora_softprompt",
        text_lora_rank: int = 16,
        text_lora_alpha: float = 2.0,
        text_adapt_weight: float = 0.20,
        text_trust_mu: float = 2.5,
        text_max_w: float = 0.25,
        soft_prompt_ctx_len: int = 4,
        soft_prompt_init_phrase: str = "a photo of a",
        text_align_rank: int = 16,
        text_anchor_mode: str = "carrier_diff",
        text_anchor_hinge_diff: bool = False,
        text_cone_margin: float = 0.70,
        text_gram_weight: float = 0.50,
        text_stage_uniform: bool = True,
        hybrid_alpha_max: float = 0.15,
        attn_dim: int = 64,
        scan_dim: int = 32,
        key_rank: int = 32,
        attn_tau: float = 1.50,
        dfg_beta: float = 0.0,
        use_dcs: bool = True,
        shared_simplex: bool = True,
        q_bias: bool = False,
        use_cosine_qk: bool = True,
        center_qk_keys: bool = False,
        norm_before_dfg_fusion: bool = False,
        proto_dim: int = 16,
        boq_num_queries: int = 0,
        boq_dim: int = 8,
        num_sinks: int = 4,
        sink_ratio_threshold: float | None = SINK_RATIO_THRESHOLD,
        sink_neighbor_ratio: float = SINK_NEIGHBOR_RATIO_THRESHOLD,
        max_sinks: int = SINK_MAX_COUNT,
        keep_ratios: tuple[float, float] = (1.0, 1.0),
        pruning_layers: tuple[int, int] | None = None,
        use_vv_seg: bool = True,
        vv_mode: str = "hybrid19",
        image_levels: tuple[int, ...] | list[int] | None = None,
        text_levels: tuple[int, ...] | list[int] | None = None,
        det_topk: int = 68,
        det_logit_scale: float = 2.5,
        img_size: int = IMG_SIZE,
        decoder_mode: str = "adaptive",
        blur_in_train: bool = True,
        prob_space_smoothing: bool = False,
        decoder_bounded_gates: bool = True,
        decoder_mid_kernel: int = 7,
        decoder_mid_sigma: float = 1.0,
        unit_axis_seg_head: bool = False,
        ortho_seg_diff: bool = True,
        use_seg_prior_bias: bool = True,
        unit_axis_eps_delta: float = 0.0,
        seg_calib_init_scale: float = 5.0,
        seg_calib_init_bias: float | tuple[float, ...] | list[float] = 1.0,
        seg_calib_max_scale: float = 20.0,
        seg_calib_min_bias: float = -1.0,
        seg_calib_max_bias: float = 4.0,
        seg_calib_threshold_centered: bool = False,
        unit_axis_det_head: bool = False,
        ortho_det_diff: bool = False,
        det_calib_init_scale: float = 4.5,
        det_calib_init_bias: float | tuple[float, ...] | list[float] = 0.0,
        det_calib_max_scale: float = 10.0,
        det_calib_min_bias: float = -3.0,
        det_calib_max_bias: float = 3.0,
        det_gem_beta_max: float = 0.12,
        det_gem_beta_shift: float = 1.0,
        smooth_head_gamma_w0: bool = False,
        seg_nl_act: str = "leaky_relu",
        det_nl_act: str = "leaky_relu",
        head_nl_dropout: float = 0.0,
        zero_head_ln_bias: bool = False,
        smooth_calib_bounds: bool = False,
        seg_calib_min_scale: float = 1.0,
        det_calib_min_scale: float = 1.0,
        train_blur_fine_only: bool = False,
        det_seg_attn_tau: float = 0.0,
        det_gem_on_seg: bool = False,
        det_calib_threshold_centered: bool = False,
        det_tri_evidence: bool = False,
        det_tri_weights: tuple[float, float, float] | list[float] = (0.35, 0.35, 0.30),
        det_seg_peak_fusion: bool = False,
        det_seg_peak_weight: float = 0.35,
        det_seg_peak_center: float = 0.5,
        det_seg_peak_scale: float = 3.0,
        use_peer_centering: bool = False,
        peer_centering_weight: float = 0.50,
        peer_topk: int = 16,
        peer_excl_radius: int = 6,
        peer_sim_thresh: float = 0.80,
        peer_sim_temp: float = 0.05,
        peer_mode: str = "mean",
        propagate_merged_bg: bool = True,
        n_bg_clusters: int = DEFAULT_N_BG_CLUSTERS,
        bg_cluster_mode: str = DEFAULT_BG_CLUSTER_MODE,
        t0_mode: str = "clip_proj",
        use_protocops: bool = False,
        shuffle_protocops_delta: bool = False,
        mask_sinks_in_sparse_attn: bool = False,
        use_vlad: bool = False,
    ):
        super().__init__()
        if n_groups not in (2, 3, 4, 6):
            raise ValueError(f"n_groups must be in (2, 3, 4, 6), got {n_groups}")
        if text_mode not in ("internal_lora_softprompt", "cached_stage_align"):
            raise ValueError(f"Unsupported text_mode={text_mode!r}")
        if t0_mode not in ("clip_proj", "raw_eos_ln"):
            raise ValueError(f"Unsupported t0_mode={t0_mode!r}")
        if int(n_bg_clusters) not in (1, 4):
            raise ValueError(f"n_bg_clusters must be 1 or 4, got {n_bg_clusters}")
        if bg_cluster_mode not in ("spherical_kmeans", "quadrant"):
            raise ValueError(f"Unsupported bg_cluster_mode={bg_cluster_mode!r}")
        if text_anchor_mode not in ("carrier_diff", "legacy"):
            raise ValueError(f"Unsupported text_anchor_mode={text_anchor_mode!r}")

        if vv_mode not in ("hybrid19", "dual19", "dual13", "tap"):
            raise ValueError(f"Unsupported vv_mode={vv_mode!r}; expected 'hybrid19', 'dual19', 'dual13', or 'tap'")
        self.clipmodel = clip_model
        self.image_encoder = clip_model.visual
        self.tokenizer_fn = tokenizer_fn
        self.n_groups = int(n_groups)
        self.img_size = int(img_size)
        self.grid_side = PATCH_GRID
        self.num_patches = NUM_PATCHES
        self.num_sinks = int(num_sinks)
        self.sink_ratio_threshold = None if sink_ratio_threshold is None else float(sink_ratio_threshold)
        self.sink_neighbor_ratio = float(sink_neighbor_ratio)
        self.max_sinks = int(max_sinks)
        self.boq_num_queries = int(boq_num_queries)
        self.boq_dim = int(boq_dim)
        self.keep_ratios = (float(keep_ratios[0]), float(keep_ratios[1]))
        self.use_vv_seg = bool(use_vv_seg)
        self.vv_mode = str(vv_mode)
        self.det_topk = int(det_topk)
        self.det_logit_scale = float(det_logit_scale)
        self.decoder_mode = str(decoder_mode)
        self.blur_in_train = bool(blur_in_train)
        self.prob_space_smoothing = bool(prob_space_smoothing)
        self.decoder_bounded_gates = bool(decoder_bounded_gates)
        self.decoder_mid_kernel = int(decoder_mid_kernel)
        self.decoder_mid_sigma = float(decoder_mid_sigma)
        self.unit_axis_seg_head = bool(unit_axis_seg_head)
        self.ortho_seg_diff = bool(ortho_seg_diff)
        self.use_seg_prior_bias = bool(use_seg_prior_bias)
        self.unit_axis_eps_delta = float(unit_axis_eps_delta)
        self.seg_calib_init_scale = float(seg_calib_init_scale)
        self.seg_calib_init_bias: float | tuple[float, ...] = (
            tuple(float(x) for x in seg_calib_init_bias)
            if isinstance(seg_calib_init_bias, (tuple, list))
            else float(seg_calib_init_bias)
        )
        self.seg_calib_max_scale = float(seg_calib_max_scale)
        self.seg_calib_min_bias = float(seg_calib_min_bias)
        self.seg_calib_max_bias = float(seg_calib_max_bias)
        self.seg_calib_threshold_centered = bool(seg_calib_threshold_centered)
        self.unit_axis_det_head = bool(unit_axis_det_head)
        self.ortho_det_diff = bool(ortho_det_diff)
        self.det_calib_init_scale = float(det_calib_init_scale)
        self.det_calib_init_bias: float | tuple[float, ...] = (
            tuple(float(x) for x in det_calib_init_bias)
            if isinstance(det_calib_init_bias, (tuple, list))
            else float(det_calib_init_bias)
        )
        self.det_calib_max_scale = float(det_calib_max_scale)
        self.det_calib_min_bias = float(det_calib_min_bias)
        self.det_calib_max_bias = float(det_calib_max_bias)
        self.det_gem_beta_max = float(det_gem_beta_max)
        self.det_gem_beta_shift = float(det_gem_beta_shift)
        self.smooth_head_gamma_w0 = bool(smooth_head_gamma_w0)
        if str(seg_nl_act) not in ("leaky_relu", "tanh"):
            raise ValueError(f"Unsupported seg_nl_act={seg_nl_act!r}; expected 'leaky_relu' or 'tanh'")
        self.seg_nl_act = str(seg_nl_act)
        self.det_nl_act = str(det_nl_act)
        self.head_nl_dropout = float(head_nl_dropout)
        self.zero_head_ln_bias = bool(zero_head_ln_bias)
        self.smooth_calib_bounds = bool(smooth_calib_bounds)
        self.seg_calib_min_scale = float(seg_calib_min_scale)
        self.det_calib_min_scale = float(det_calib_min_scale)
        self.train_blur_fine_only = bool(train_blur_fine_only)
        self.det_seg_attn_tau = float(det_seg_attn_tau)
        self.det_gem_on_seg = bool(det_gem_on_seg)
        self.det_calib_threshold_centered = bool(det_calib_threshold_centered)
        self.det_tri_evidence = bool(det_tri_evidence)
        if len(det_tri_weights) != 3:
            raise ValueError(f"det_tri_weights must have 3 floats, got {det_tri_weights}")
        self.det_tri_weights: tuple[float, float, float] = tuple(float(x) for x in det_tri_weights)
        if bool(det_seg_peak_fusion) and self.det_tri_evidence:
            raise ValueError("det_seg_peak_fusion and det_tri_evidence are mutually exclusive")
        if not (0.0 <= float(det_seg_peak_weight) <= 1.0):
            raise ValueError(f"det_seg_peak_weight must be in [0, 1], got {det_seg_peak_weight}")
        if float(det_seg_peak_scale) <= 0.0:
            raise ValueError(f"det_seg_peak_scale must be positive, got {det_seg_peak_scale}")
        self.det_seg_peak_fusion = bool(det_seg_peak_fusion)
        self.det_seg_peak_weight = float(det_seg_peak_weight)
        self.det_seg_peak_center = float(det_seg_peak_center)
        self.det_seg_peak_scale = float(det_seg_peak_scale)
        if not (0.0 <= float(peer_centering_weight) <= 1.0):
            raise ValueError(f"peer_centering_weight must be in [0, 1], got {peer_centering_weight}")
        if int(peer_topk) < 1:
            raise ValueError(f"peer_topk must be >= 1, got {peer_topk}")
        if int(peer_excl_radius) < 0:
            raise ValueError(f"peer_excl_radius must be >= 0, got {peer_excl_radius}")
        if float(peer_sim_temp) <= 0.0:
            raise ValueError(f"peer_sim_temp must be positive, got {peer_sim_temp}")
        if str(peer_mode) not in ("mean", "q25_norm_gate"):
            raise ValueError(f"Unsupported peer_mode={peer_mode!r}; expected 'mean' or 'q25_norm_gate'")
        self.use_peer_centering = bool(use_peer_centering)
        self.peer_centering_weight = float(peer_centering_weight)
        self.peer_topk = int(peer_topk)
        self.peer_excl_radius = int(peer_excl_radius)
        self.peer_sim_thresh = float(peer_sim_thresh)
        self.peer_sim_temp = float(peer_sim_temp)
        self.peer_mode = str(peer_mode)
        self._peer_excl_mask_cache: dict[tuple[int, int, int, str], torch.Tensor] = {}
        self.ssdf = bool(ssdf)
        if self.ssdf:
            if self.n_groups != 2 or not post_ln_head_mode or self.use_peer_centering:
                raise ValueError("SSDF requires two Post-LN stages and post-hoc peer only")
            if arch_version not in (None, "v14-N2-SSDF-CLIP"):
                raise ValueError("SSDF architecture mismatch")
            self.arch_version = "v14-N2-SSDF-CLIP"
        elif arch_version == "v14-N2-SSDF-CLIP":
            raise ValueError("Missing SSDF checkpoint flag")
        elif arch_version is not None:
            self.arch_version = str(arch_version)
        elif self.n_groups == 2 and self.use_peer_centering and self.peer_mode == "q25_norm_gate":
            self.arch_version = "v12-N2-PeerCLIP"
        elif (self.n_groups == 2 and post_ln_head_mode and self.seg_nl_act == "tanh"
              and self.det_nl_act == "tanh" and not self.det_tri_evidence):
            self.arch_version = "v12-N2-CleanCore"
        elif self.use_peer_centering and self.peer_mode == "q25_norm_gate":
            self.arch_version = "v11-NormalGated-PeerCLIP"
        elif self.use_peer_centering:
            self.arch_version = "v10-Balanced-PeerCLIP"
        elif (
            bool(post_ln_head_mode)
            and self.seg_nl_act == "tanh"
            and self.det_nl_act == "tanh"
            and (not self.det_tri_evidence)
            and float(nl_gate_max) > 0.35
        ):
            self.arch_version = "v11-CleanCore"
        elif bool(post_ln_head_mode) and self.seg_nl_act == "tanh" and self.det_nl_act == "tanh":
            self.arch_version = "v10-CleanCore"
        elif (
            self.unit_axis_seg_head
            and self.unit_axis_det_head
            and self.ortho_seg_diff
            and not self.use_vv_seg
            and self.det_seg_peak_fusion
        ):
            self.arch_version = "v9.2b-DecoupledDualOrtho"
        elif (
            self.unit_axis_seg_head
            and self.unit_axis_det_head
            and self.ortho_seg_diff
            and not self.use_vv_seg
            and (self.det_tri_evidence or self.smooth_calib_bounds or self.zero_head_ln_bias)
        ):
            self.arch_version = "v9.2-GroundedDualOrtho"
        elif self.unit_axis_seg_head and self.unit_axis_det_head and self.ortho_seg_diff and not self.use_vv_seg:
            self.arch_version = "v9.1-DualOrthoUnit"
        elif self.unit_axis_seg_head and self.ortho_seg_diff and not self.use_vv_seg:
            self.arch_version = "v9.0-OrthoUnit"
        else:
            self.arch_version = "v8.5-HybridVV"
        self.propagate_merged_bg = bool(propagate_merged_bg)
        self.n_bg_clusters = int(n_bg_clusters)
        self.bg_cluster_mode = str(bg_cluster_mode)
        self.text_mode = str(text_mode)
        self.text_lora_rank = int(text_lora_rank)
        self.text_adapt_weight = float(text_adapt_weight)
        self.text_trust_mu = max(float(text_trust_mu), 1e-6)
        self.text_max_w = float(text_max_w)
        self.soft_prompt_ctx_len = int(soft_prompt_ctx_len)
        self.t0_mode = str(t0_mode)
        self.text_anchor_mode = str(text_anchor_mode)
        self.text_anchor_hinge_diff = bool(text_anchor_hinge_diff)
        self.text_cone_margin = float(text_cone_margin)
        self.text_gram_weight = float(text_gram_weight)
        self.text_stage_uniform = bool(text_stage_uniform)
        self.hybrid_alpha_max = float(hybrid_alpha_max)
        self.use_protocops = bool(use_protocops)
        self.proto_dim = int(proto_dim)
        self.shuffle_protocops_delta = bool(shuffle_protocops_delta)
        self.mask_sinks_in_sparse_attn = bool(mask_sinks_in_sparse_attn)
        self.use_vlad = bool(use_vlad)
        self.use_dcs = bool(use_dcs)
        self.shared_simplex = bool(shared_simplex)
        self.q_bias = bool(q_bias)
        self.use_cosine_qk = bool(use_cosine_qk)
        self.center_qk_keys = bool(center_qk_keys)
        self.norm_before_dfg_fusion = bool(norm_before_dfg_fusion)
        self.dw_lora_alpha = float(dw_lora_alpha)
        if float(dw_trust_mu) <= 0.0:
            raise ValueError(f"dw_trust_mu must be positive, got {dw_trust_mu}")
        self.dw_trust_mu = float(dw_trust_mu)
        self.dw_max_w = float(dw_max_w)
        self.smooth_dw_gate = bool(smooth_dw_gate)
        self.dw_use_silu = bool(dw_use_silu)
        self.dw_use_bias = bool(dw_use_bias)
        self.dw_use_id = bool(dw_use_id)
        self.head_nl_negative_slope = float(head_nl_negative_slope)
        self.stage_ln_clip_last_only = bool(stage_ln_clip_last_only)
        self.post_ln_head_mode = bool(post_ln_head_mode)
        self.seg_stage2_post_ln = bool(seg_stage2_post_ln)
        self.nl_gate_max = float(nl_gate_max)
        self.nl_gate_init = float(nl_gate_init)
        self._folded_eval_enabled: bool = False
        self._raw_t0_cache: dict[tuple[str, str], torch.Tensor] = {}

        if isinstance(image_adapt_weight, (tuple, list)):
            if len(image_adapt_weight) == self.n_groups:
                self.image_adapt_weights: tuple[float, ...] = tuple(float(x) for x in image_adapt_weight)
            else:
                self.image_adapt_weights = tuple([0.20] * (self.n_groups - 1) + [0.15])
        else:
            self.image_adapt_weights = tuple([float(image_adapt_weight)] * self.n_groups)

        if gamma_w0_inits is None:
            base_det_w0: tuple[float, ...] = (
                tuple([0.05] * (self.n_groups - 1) + [0.35]) if self.n_groups >= 2 else (0.35,)
            )
            self.gamma_w0_inits = base_det_w0
        else:
            self.gamma_w0_inits = tuple(float(x) for x in gamma_w0_inits)

        is_hybrid19 = bool(self.use_vv_seg and self.vv_mode == "hybrid19")
        if seg_gamma_w0_inits is None:
            if is_hybrid19 and gamma_w0_inits is None:
                self.seg_gamma_w0_inits: tuple[float, ...] = (
                    tuple([0.05] * (self.n_groups - 1) + [0.85]) if self.n_groups >= 2 else (0.85,)
                )
            elif self.use_vv_seg and gamma_w0_inits is None:
                self.seg_gamma_w0_inits = tuple([1.0] * self.n_groups)
            else:
                self.seg_gamma_w0_inits = self.gamma_w0_inits
        else:
            self.seg_gamma_w0_inits = tuple(float(x) for x in seg_gamma_w0_inits)

        if det_gamma_w0_inits is None:
            self.det_gamma_w0_inits: tuple[float, ...] = self.gamma_w0_inits
        else:
            self.det_gamma_w0_inits = tuple(float(x) for x in det_gamma_w0_inits)

        if image_levels is not None:
            if len(image_levels) != self.n_groups:
                raise ValueError(f"Expected {self.n_groups} image_levels, got {image_levels}")
            self.image_levels = [int(x) for x in image_levels]
        elif self.use_vv_seg and (not is_hybrid19) and self.n_groups == 3:
            self.image_levels = [12, 18, 24]
        else:
            image_step = 24 // self.n_groups
            self.image_levels = [t for t in range(image_step, 24 + 1, image_step)]

        if text_levels is not None:
            if len(text_levels) != self.n_groups:
                raise ValueError(f"Expected {self.n_groups} text_levels, got {text_levels}")
            self.text_levels = [int(x) for x in text_levels]
        elif self.use_vv_seg and (not is_hybrid19) and self.n_groups == 3:
            self.text_levels = [6, 9, 12]
        else:
            text_step = 12 // self.n_groups
            self.text_levels = [t for t in range(text_step, 12 + 1, text_step)]
        if pruning_layers is None:
            self.pruning_layers = DEFAULT_PRUNING_LAYERS
        else:
            self.pruning_layers = (int(pruning_layers[0]), int(pruning_layers[1]))

        # Ensure frozen CLIP parameters remain completely frozen
        for p in self.clipmodel.parameters():
            p.requires_grad = False

        # Trainable v8.4-Tier2 visual & text adapters (2,143,327 params for G=3 A5_full)
        self.dw_adapters = nn.ModuleList([
            DWRepConvLoRA(
                1024,
                1024,
                lora_rank=dw_lora_rank,
                lora_alpha=dw_lora_alpha,
                groups=dw_groups,
                use_silu=self.dw_use_silu,
                use_bias=self.dw_use_bias,
                use_id_branch=self.dw_use_id,
            )
            for _ in range(self.n_groups)
        ])
        self.m_i_w = nn.ModuleList([
            AddWeight(adapt_weight=self.image_adapt_weights[g_idx], d_model=1024, change_x=False)
            for g_idx in range(self.n_groups)
        ])
        eff_det_nl_r = int(head_nl_rank if det_nl_rank is None else det_nl_rank)
        eff_det_nl_a = float(eff_det_nl_r if det_nl_alpha is None else det_nl_alpha)
        if seg_gamma_w0_mins is None:
            self.seg_gamma_w0_mins: tuple[float, ...] = tuple(
                [0.0] * (self.n_groups - 1) + ([0.35] if is_hybrid19 else [0.0])
            )
        else:
            if len(seg_gamma_w0_mins) != self.n_groups:
                raise ValueError(f"Expected {self.n_groups} seg_gamma_w0_mins, got {seg_gamma_w0_mins}")
            self.seg_gamma_w0_mins = tuple(float(x) for x in seg_gamma_w0_mins)
        if det_gamma_w0_mins is None:
            self.det_gamma_w0_mins: tuple[float, ...] = tuple(
                [0.0] * (self.n_groups - 1) + ([0.25] if is_hybrid19 else [0.0])
            )
        else:
            if len(det_gamma_w0_mins) != self.n_groups:
                raise ValueError(f"Expected {self.n_groups} det_gamma_w0_mins, got {det_gamma_w0_mins}")
            self.det_gamma_w0_mins = tuple(float(x) for x in det_gamma_w0_mins)
        if seg_gamma_w0_maxs is None:
            self.seg_gamma_w0_maxs: tuple[float, ...] | None = None
        else:
            if len(seg_gamma_w0_maxs) != self.n_groups:
                raise ValueError(f"Expected {self.n_groups} seg_gamma_w0_maxs, got {seg_gamma_w0_maxs}")
            self.seg_gamma_w0_maxs = tuple(float(x) for x in seg_gamma_w0_maxs)
        if det_gamma_w0_maxs is None:
            self.det_gamma_w0_maxs: tuple[float, ...] | None = None
        else:
            if len(det_gamma_w0_maxs) != self.n_groups:
                raise ValueError(f"Expected {self.n_groups} det_gamma_w0_maxs, got {det_gamma_w0_maxs}")
            self.det_gamma_w0_maxs = tuple(float(x) for x in det_gamma_w0_maxs)
        self.task_heads = DualCLIPAnchoredTaskHeads(
            ln_post=self.image_encoder.ln_post,
            clip_visual_proj=self.image_encoder.proj,
            n_groups=self.n_groups,
            rank=head_rank,
            alpha=head_alpha,
            seg_nl_rank=head_nl_rank,
            seg_nl_alpha=head_nl_alpha,
            det_nl_rank=eff_det_nl_r,
            det_nl_alpha=eff_det_nl_a,
            gamma_w0_inits=self.gamma_w0_inits,
            seg_gamma_w0_inits=self.seg_gamma_w0_inits,
            det_gamma_w0_inits=self.det_gamma_w0_inits,
            nl_negative_slope=self.head_nl_negative_slope,
            stage_ln_clip_last_only=self.stage_ln_clip_last_only,
            post_ln_mode=self.post_ln_head_mode,
            nl_gate_max=self.nl_gate_max,
            nl_gate_init=self.nl_gate_init,
            seg_stage2_post_ln=self.seg_stage2_post_ln,
            seg_gamma_w0_mins=self.seg_gamma_w0_mins,
            det_gamma_w0_mins=self.det_gamma_w0_mins,
            seg_gamma_w0_maxs=self.seg_gamma_w0_maxs,
            det_gamma_w0_maxs=self.det_gamma_w0_maxs,
            smooth_gamma_w0=self.smooth_head_gamma_w0,
            seg_nl_act=self.seg_nl_act,
            det_nl_act=self.det_nl_act,
            head_nl_dropout=self.head_nl_dropout,
            zero_head_ln_bias=self.zero_head_ln_bias,
            nonlinear=True,
        )
        if self.unit_axis_seg_head:
            self.seg_logit_calib = UnitAxisSegLogitCalibrator(
                n_groups=self.n_groups,
                init_scale=self.seg_calib_init_scale,
                init_bias=self.seg_calib_init_bias,
                max_scale=self.seg_calib_max_scale,
                min_bias=self.seg_calib_min_bias,
                max_bias=self.seg_calib_max_bias,
                threshold_centered=self.seg_calib_threshold_centered,
                smooth_bounds=self.smooth_calib_bounds,
                min_scale=self.seg_calib_min_scale,
            )
            self.seg_prior_bias = None
        else:
            self.seg_logit_calib = None
            if self.use_seg_prior_bias:
                self.seg_prior_bias = nn.Parameter(torch.tensor(-1.1, dtype=torch.float32))
            else:
                self.seg_prior_bias = None
        if self.unit_axis_det_head:
            self.det_logit_calib = UnitAxisSegLogitCalibrator(
                n_groups=self.n_groups,
                init_scale=self.det_calib_init_scale,
                init_bias=self.det_calib_init_bias,
                max_scale=self.det_calib_max_scale,
                min_bias=self.det_calib_min_bias,
                max_bias=self.det_calib_max_bias,
                threshold_centered=self.det_calib_threshold_centered,
                smooth_bounds=self.smooth_calib_bounds,
                min_scale=self.det_calib_min_scale,
            )
        else:
            self.det_logit_calib = None
        if self.det_tri_evidence:
            self.det_tri_cls_calib = UnitAxisSegLogitCalibrator(
                n_groups=1,
                init_scale=14.0,
                init_bias=0.03,
                max_scale=24.0,
                min_bias=-0.10,
                max_bias=0.25,
                threshold_centered=True,
                smooth_bounds=True,
                min_scale=4.0,
            )
        else:
            self.det_tri_cls_calib = None
        if self.text_mode == "internal_lora_softprompt":
            self.internal_text = InternalTextAdapter(
                n_groups=self.n_groups,
                text_dim=768,
                lora_rank=self.text_lora_rank,
                lora_alpha=text_lora_alpha,
                text_adapt_weight=self.text_adapt_weight,
                ctx_len=self.soft_prompt_ctx_len,
                init_phrase=soft_prompt_init_phrase,
                clip_model=clip_model,
                tokenizer_fn=tokenizer_fn,
                apply_text_projection=(self.t0_mode == "clip_proj"),
                text_trust_mu=self.text_trust_mu,
                text_max_w=self.text_max_w,
            )
            self.text_aligner = None
        else:
            self.internal_text = None
            self.text_aligner = StageTextAligner(
                n_groups=self.n_groups,
                text_dim=768,
                rank=text_align_rank,
            )

        self.attn_gateway = CompactAttentionGateway(
            n_groups=self.n_groups,
            text_dim=768,
            attn_dim=attn_dim,
            scan_dim=scan_dim,
            key_rank=key_rank,
            tau=attn_tau,
            dfg_beta=dfg_beta,
            shared_simplex=self.shared_simplex,
            q_bias=self.q_bias,
            use_cosine_qk=self.use_cosine_qk,
            use_dcs=self.use_dcs,
            center_qk_keys=self.center_qk_keys,
        )
        if self.use_protocops:
            self.lite_protocops = LiteProtoCoPS(
                text_dim=768,
                n_groups=self.n_groups,
                proto_dim=self.proto_dim,
                boq_num_queries=self.boq_num_queries,
                boq_dim=self.boq_dim,
            )
        else:
            self.lite_protocops = None
        self.decoder = ScaleAdaptiveDualKernelDecoder(
            mid_kernel=self.decoder_mid_kernel,
            mid_sigma=self.decoder_mid_sigma,
            decoder_mode=self.decoder_mode,
            blur_in_train=self.blur_in_train,
            bounded_gates=self.decoder_bounded_gates,
            prob_space_smoothing=self.prob_space_smoothing,
            train_blur_fine_only=self.train_blur_fine_only,
        )
        self.vpr_gates = VPRDomainGates(n_groups=self.n_groups, use_vlad=self.use_vlad)
        if self.ssdf:
            if self.image_levels != [12, 24] or self.text_levels != [6, 12] or self.keep_ratios != (1., 1.):
                raise ValueError("SSDF requires dense blocks 12/24 and text levels 6/12")
            self.ssdf_gates = nn.ModuleList(
                nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 4)) for _ in range(2)
            )

    def adapter_parameter_names(self) -> list[str]:
        """Exact sorted allowlist of active trainable adapter Parameter names (0 dead/unused params)."""
        active: list[str] = []
        for name, param in sorted(self.named_parameters(), key=lambda x: x[0]):
            top = name.split(".", 1)[0]
            if top not in self._ADAPTER_SUBMODULES:
                continue
            if top == "seg_logit_calib" and not self.unit_axis_seg_head:
                continue
            if top == "det_logit_calib" and (not self.unit_axis_det_head or self.det_logit_calib is None):
                continue
            if top == "det_tri_cls_calib" and (not self.det_tri_evidence or self.det_tri_cls_calib is None):
                continue
            if top == "seg_prior_bias" and (self.seg_prior_bias is None or self.unit_axis_seg_head):
                continue
            if top == "task_heads" and not param.requires_grad:
                continue
            if top == "decoder" and self.decoder_mode != "adaptive":
                continue
            if top == "lite_protocops" and not self.use_protocops:
                continue
            if top == "internal_text" and self.text_mode != "internal_lora_softprompt":
                continue
            if top == "text_aligner" and self.text_mode != "cached_stage_align":
                continue
            if name.startswith("vpr_gates.vlad_raw_gamma") and not self.use_vlad:
                continue
            if not param.requires_grad and top == "decoder":
                continue
            active.append(name)
        return active

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        """Export strictly adapter-only parameters (< 10 MB, 0 frozen CLIP/buffer tensors)."""
        allow = set(self.adapter_parameter_names())
        return {
            name: param.detach().cpu().clone()
            for name, param in self.named_parameters()
            if name in allow
        }

    def load_adapter_state_dict(self, adapter_sd: Mapping[str, torch.Tensor], *, strict: bool = True) -> None:
        """Load strictly verified adapter parameters and synchronize eval folded weights."""
        if not isinstance(adapter_sd, Mapping) or len(adapter_sd) == 0:
            raise ValueError("Refusing to load empty or non-mapping adapter state_dict")

        for k in adapter_sd:
            if k.startswith("clipmodel.") or k.startswith("image_encoder."):
                raise ValueError(f"Forbidden frozen backbone key {k!r} found in adapter state_dict")

        expected = set(self.adapter_parameter_names())
        provided = set(adapter_sd.keys())
        if strict and provided != expected:
            missing = sorted(expected - provided)
            unexpected = sorted(provided - expected)
            raise ValueError(
                f"Adapter state_dict key mismatch (strict=True): "
                f"missing={missing[:5]} ({len(missing)}), unexpected={unexpected[:5]} ({len(unexpected)})"
            )

        param_map = dict(self.named_parameters())
        for key in sorted(provided & expected):
            tensor = adapter_sd[key]
            param = param_map[key]
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch for adapter parameter {key!r}: "
                    f"checkpoint {tuple(tensor.shape)} != model {tuple(param.shape)}"
                )

        with torch.no_grad():
            for key in sorted(provided & expected):
                param = param_map[key]
                param.data.copy_(adapter_sd[key].to(device=param.device, dtype=param.dtype))

        self.set_folded_eval(not self.training)

    def get_architecture_config(self) -> dict:
        return {
            "arch_version": self.arch_version,
            **({"ssdf": True} if self.ssdf else {}),
            "n_groups": self.n_groups,
            "pruning_layers": list(self.pruning_layers),
            "keep_ratios_eval": list(self.keep_ratios),
            "use_vv_seg": self.use_vv_seg,
            "vv_mode": self.vv_mode,
            "image_levels": list(self.image_levels),
            "text_levels": list(self.text_levels),
            "alpha_current": float(self.lite_protocops.alpha_current) if self.lite_protocops is not None else 0.0,
            "hybrid_alpha_current": float(self.internal_text.hybrid_alpha_current) if self.internal_text is not None else 0.0,
            "dfg_beta_current": float(self.attn_gateway.dfg_beta),
            "decoder_mode": self.decoder_mode,
            "blur_in_train": self.blur_in_train,
            "prob_space_smoothing": self.prob_space_smoothing,
            "decoder_bounded_gates": self.decoder_bounded_gates,
            "decoder_mid_kernel": self.decoder_mid_kernel,
            "decoder_mid_sigma": self.decoder_mid_sigma,
            "unit_axis_seg_head": self.unit_axis_seg_head,
            "ortho_seg_diff": self.ortho_seg_diff,
            "use_seg_prior_bias": self.use_seg_prior_bias,
            "unit_axis_eps_delta": self.unit_axis_eps_delta,
            "seg_calib_init_scale": self.seg_calib_init_scale,
            "seg_calib_init_bias": (
                list(self.seg_calib_init_bias)
                if isinstance(self.seg_calib_init_bias, tuple)
                else self.seg_calib_init_bias
            ),
            "seg_calib_max_scale": self.seg_calib_max_scale,
            "seg_calib_min_bias": self.seg_calib_min_bias,
            "seg_calib_max_bias": self.seg_calib_max_bias,
            "seg_calib_threshold_centered": self.seg_calib_threshold_centered,
            "unit_axis_det_head": self.unit_axis_det_head,
            "ortho_det_diff": self.ortho_det_diff,
            "det_calib_init_scale": self.det_calib_init_scale,
            "det_calib_init_bias": (
                list(self.det_calib_init_bias)
                if isinstance(self.det_calib_init_bias, tuple)
                else self.det_calib_init_bias
            ),
            "det_calib_max_scale": self.det_calib_max_scale,
            "det_calib_min_bias": self.det_calib_min_bias,
            "det_calib_max_bias": self.det_calib_max_bias,
            "det_gem_beta_max": self.det_gem_beta_max,
            "det_gem_beta_shift": self.det_gem_beta_shift,
            "smooth_head_gamma_w0": self.smooth_head_gamma_w0,
            "seg_nl_act": self.seg_nl_act,
            "det_nl_act": self.det_nl_act,
            "head_nl_dropout": self.head_nl_dropout,
            "zero_head_ln_bias": self.zero_head_ln_bias,
            "use_peer_centering": self.use_peer_centering,
            "peer_centering_weight": self.peer_centering_weight,
            "peer_topk": self.peer_topk,
            "peer_excl_radius": self.peer_excl_radius,
            "peer_sim_thresh": self.peer_sim_thresh,
            "peer_sim_temp": self.peer_sim_temp,
            "peer_mode": self.peer_mode,
            "smooth_calib_bounds": self.smooth_calib_bounds,
            "seg_calib_min_scale": self.seg_calib_min_scale,
            "det_calib_min_scale": self.det_calib_min_scale,
            "train_blur_fine_only": self.train_blur_fine_only,
            "det_seg_attn_tau": self.det_seg_attn_tau,
            "det_gem_on_seg": self.det_gem_on_seg,
            "det_calib_threshold_centered": self.det_calib_threshold_centered,
            "det_tri_evidence": self.det_tri_evidence,
            "det_tri_weights": list(self.det_tri_weights),
            "det_seg_peak_fusion": self.det_seg_peak_fusion,
            "det_seg_peak_weight": self.det_seg_peak_weight,
            "det_seg_peak_center": self.det_seg_peak_center,
            "det_seg_peak_scale": self.det_seg_peak_scale,
            "propagate_merged_bg": self.propagate_merged_bg,
            "n_bg_clusters": self.n_bg_clusters,
            "bg_cluster_mode": self.bg_cluster_mode,
            "text_mode": self.text_mode,
            "text_lora_rank": self.text_lora_rank,
            "text_adapt_weight": self.text_adapt_weight,
            "text_trust_mu": self.text_trust_mu,
            "text_max_w": self.text_max_w,
            "soft_prompt_ctx_len": self.soft_prompt_ctx_len,
            "t0_mode": self.t0_mode,
            "text_anchor_mode": self.text_anchor_mode,
            "text_anchor_hinge_diff": self.text_anchor_hinge_diff,
            "text_cone_margin": self.text_cone_margin,
            "text_gram_weight": self.text_gram_weight,
            "text_stage_uniform": self.text_stage_uniform,
            "hybrid_alpha_max": self.hybrid_alpha_max,
            "use_protocops": self.use_protocops,
            "shuffle_protocops_delta": self.shuffle_protocops_delta,
            "mask_sinks_in_sparse_attn": self.mask_sinks_in_sparse_attn,
            "use_vlad": self.use_vlad,
            "use_dcs": self.use_dcs,
            "shared_simplex": self.shared_simplex,
            "q_bias": self.q_bias,
            "use_cosine_qk": self.use_cosine_qk,
            "center_qk_keys": self.center_qk_keys,
            "norm_before_dfg_fusion": self.norm_before_dfg_fusion,
            "image_adapt_weights": list(self.image_adapt_weights),
            "num_sinks": self.num_sinks,
            "sink_ratio_threshold": self.sink_ratio_threshold,
            "sink_neighbor_ratio": self.sink_neighbor_ratio,
            "max_sinks": self.max_sinks,
            "dw_lora_rank": int(self.dw_adapters[0].lora_rank),
            "dw_lora_alpha": self.dw_lora_alpha,
            "dw_trust_mu": self.dw_trust_mu,
            "dw_max_w": self.dw_max_w,
            "smooth_dw_gate": self.smooth_dw_gate,
            "dw_groups": int(self.dw_adapters[0].groups),
            "dw_use_silu": self.dw_use_silu,
            "dw_use_bias": self.dw_use_bias,
            "dw_use_id": self.dw_use_id,
            "proto_dim": int(self.lite_protocops.proto_dim) if self.lite_protocops is not None else self.proto_dim,
            "boq_num_queries": self.boq_num_queries,
            "boq_dim": self.boq_dim,
            "det_topk": self.det_topk,
            "det_logit_scale": self.det_logit_scale,
            "head_rank": int(self.task_heads.seg_proj[0].rank),
            "head_nl_alpha": float(self.task_heads.seg_proj[0].alpha_nl),
            "head_nl_rank": int(self.task_heads.seg_proj[0].rank_nl),
            "det_nl_rank": int(self.task_heads.det_proj[0].rank_nl),
            "det_nl_alpha": float(self.task_heads.det_proj[0].alpha_nl),
            "head_nl_negative_slope": self.head_nl_negative_slope,
            "stage_ln_clip_last_only": self.stage_ln_clip_last_only,
            "post_ln_head_mode": self.post_ln_head_mode,
            "seg_stage2_post_ln": self.seg_stage2_post_ln,
            "nl_gate_max": self.nl_gate_max,
            "nl_gate_init": self.nl_gate_init,
            "gamma_w0_inits": list(self.gamma_w0_inits),
            "seg_gamma_w0_inits": list(self.seg_gamma_w0_inits),
            "det_gamma_w0_inits": list(self.det_gamma_w0_inits),
            "seg_gamma_w0_mins": list(self.seg_gamma_w0_mins),
            "det_gamma_w0_mins": list(self.det_gamma_w0_mins),
            "seg_gamma_w0_maxs": None if self.seg_gamma_w0_maxs is None else list(self.seg_gamma_w0_maxs),
            "det_gamma_w0_maxs": None if self.det_gamma_w0_maxs is None else list(self.det_gamma_w0_maxs),
            "text_align_rank": int(self.text_aligner.rank) if self.text_aligner is not None else 0,
            "attn_dim": int(self.attn_gateway.attn_dim),
            "scan_dim": int(self.attn_gateway.dcs_branches[0].scan_dim) if self.attn_gateway.dcs_branches is not None else 0,
            "key_rank": int(self.attn_gateway.vision_text_k[0].rank),
            "attn_tau": float(self.attn_gateway.tau),
            "img_size": self.img_size,
        }

    def trainable_parameters(self) -> list[nn.Parameter]:
        allow = set(self.adapter_parameter_names())
        return [p for n, p in self.named_parameters() if n in allow and p.requires_grad]

    def count_trainable_parameters(self) -> int:
        allow = set(self.adapter_parameter_names())
        return sum(p.numel() for n, p in self.named_parameters() if n in allow and p.requires_grad)

    def parameter_breakdown(self) -> dict[str, int]:
        def _count(mod: nn.Module | None) -> int:
            return 0 if mod is None else sum(p.numel() for p in mod.parameters())

        allow = set(self.adapter_parameter_names())
        allow_total = sum(p.numel() for n, p in self.named_parameters() if n in allow)
        dec_count = _count(self.decoder) if self.decoder_mode == "adaptive" else 0
        text_align_count = _count(self.text_aligner) if self.text_aligner is not None else 0
        int_text_count = _count(self.internal_text) if self.internal_text is not None else 0
        calib_count = (
            _count(self.seg_logit_calib)
            + _count(self.det_logit_calib)
            + _count(self.det_tri_cls_calib)
            + (0 if self.seg_prior_bias is None else int(self.seg_prior_bias.numel()))
        )
        return {
            "dw_rep_conv_lora": _count(self.dw_adapters) + _count(self.m_i_w),
            "clip_anchored_heads": _count(self.task_heads.seg_proj) + _count(self.task_heads.det_proj) + calib_count,
            "task_layer_norms": _count(self.task_heads.seg_layer_norms) + _count(self.task_heads.det_layer_norms),
            "internal_text": int_text_count,
            "stage_text_align": text_align_count,
            "compact_qk_and_dcs": _count(self.attn_gateway),
            **({"ssdf_gates": _count(self.ssdf_gates)} if self.ssdf else {}),
            "lite_protocops": _count(self.lite_protocops) if self.use_protocops else 0,
            "scale_decoder_gate": dec_count,
            "vpr_gates": _count(self.vpr_gates),
            "total_trainable": allow_total,
            "active_requires_grad": self.count_trainable_parameters(),
        }

    def set_keep_ratios(self, tier1: float, tier2: float) -> None:
        self.keep_ratios = (float(tier1), float(tier2))

    def train(self, mode: bool = True):
        """Keep frozen CLIP backbone permanently in eval() mode (disables PatchDropout)."""
        super().train(mode)
        self._folded_eval_enabled = not bool(mode)
        if self.text_aligner is not None:
            self.text_aligner.clear_folded()
        if self.internal_text is not None and mode:
            self.internal_text.clear_eval_cache()
        self.clipmodel.eval()
        self.image_encoder.eval()
        return self

    def set_folded_eval(self, enabled: bool) -> None:
        """Toggle weight folding in eval() for exact Proposition 1 parity verification."""
        self._folded_eval_enabled = bool(enabled)
        if self.text_aligner is not None:
            self.text_aligner.clear_folded()
        if self.internal_text is not None:
            self.internal_text.clear_eval_cache()
        for dw in self.dw_adapters:
            dw.reparameterize() if enabled else dw.clear_reparameterized()
        for h in list(self.task_heads.seg_proj) + list(self.task_heads.det_proj):
            h.fold_weights() if enabled else h.clear_folded()
        for kp in self.attn_gateway.vision_text_k:
            kp.fold_weights() if enabled else kp.clear_folded()

    @torch.no_grad()
    def encode_frozen_text_levels(self, text_tokens: torch.Tensor) -> list[torch.Tensor]:
        """Compute frozen CLIP multi-layer text embeddings [768] in FP32 with zero trainable text params."""
        with torch.amp.autocast(device_type=text_tokens.device.type, enabled=False):
            cast_dtype = self.clipmodel.transformer.get_cast_dtype()
            x = self.clipmodel.token_embedding(text_tokens).to(cast_dtype)
            x = x + self.clipmodel.positional_embedding.to(cast_dtype)
            x = x.permute(1, 0, 2)  # NLD -> LND

            out_features = []
            for i in range(12):
                x, _ = self.clipmodel.transformer.resblocks[i](x, attn_mask=self.clipmodel.attn_mask)
                if (i + 1) in self.text_levels:
                    out_features.append(x)

            indices = text_tokens.argmax(dim=-1)
            projected = []
            for t_lnd in out_features:
                t_nld = t_lnd.permute(1, 0, 2)  # [N_prompts, L, 768]
                t_eos = t_nld[torch.arange(t_nld.shape[0], device=t_nld.device), indices]
                t_eos = self.clipmodel.ln_final(t_eos)
                if self.t0_mode == "clip_proj" and getattr(self.clipmodel, "text_projection", None) is not None:
                    t_eos = t_eos @ self.clipmodel.text_projection.to(dtype=t_eos.dtype, device=t_eos.device)
                projected.append(t_eos.float())
            return projected

    @torch.no_grad()
    def _get_or_compute_raw_t0(self, dataset_name: str, class_name: str, device: torch.device) -> torch.Tensor:
        """Compute & cache raw frozen CLIP base prototypes T_0 [n_groups, 768, 2] once per class."""
        key = (dataset_name, class_name)
        if self.lite_protocops is not None and self.lite_protocops.has_cached_t0(key):
            return self.lite_protocops.get_cached_t0(key, device=device, dtype=torch.float32)
        if key in self._raw_t0_cache:
            return self._raw_t0_cache[key].to(device=device, dtype=torch.float32)

        if self.tokenizer_fn is None:
            raise RuntimeError("tokenizer_fn is required to compute T_0 on cache miss")

        real_name = get_real_name(dataset_name, class_name)
        state_tensors = []
        for state_idx in (0, 1):
            sentences = get_prompt_sentences(real_name, state_idx)
            toks = self.tokenizer_fn(sentences).to(device)
            multi = self.encode_frozen_text_levels(toks)  # list of [N_prompts, 768]
            agg_levels = []
            for feat in multi:
                f_norm = feat / feat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                f_mean = f_norm.mean(dim=0)
                f_mean = f_mean / f_mean.norm().clamp_min(1e-6)
                agg_levels.append(f_mean.float())
            state_tensors.append(torch.stack(agg_levels, dim=0))  # [G, 768]

        t0_raw = torch.stack(state_tensors, dim=-1)  # [G, 768, 2]
        self._raw_t0_cache[key] = t0_raw.detach().clone()
        if self.lite_protocops is not None:
            self.lite_protocops.register_cached_t0(key, t0_raw)
        return t0_raw.to(device=device)

    def build_class_t0(self, dataset_name: str, class_name: str, device: torch.device) -> torch.Tensor:
        """Return per-stage aligned prototypes [n_groups, 768, 2] with 0 test-time Text Encoder calls."""
        if self.text_mode == "internal_lora_softprompt":
            assert self.internal_text is not None
            key = (dataset_name, class_name)
            if not self.training and key in self.internal_text._eval_cache:
                return self.internal_text._eval_cache[key].to(device=device, dtype=torch.float32)
            with torch.no_grad():
                t_one = self.internal_text.encode_classes_batched(
                    self.clipmodel,
                    self.tokenizer_fn,
                    dataset_name,
                    [class_name],
                    self.text_levels,
                    device,
                )[0].detach().clone()
            if not self.training:
                self.internal_text._eval_cache[key] = t_one
            return t_one

        assert self.text_aligner is not None
        t0_raw = self._get_or_compute_raw_t0(dataset_name, class_name, device)
        key = (dataset_name, class_name)
        if not self.training and self._folded_eval_enabled:
            if key in self.text_aligner._folded_cache:
                return self.text_aligner._folded_cache[key].to(device=device, dtype=torch.float32)
            with torch.no_grad():
                aligned = self.text_aligner(t0_raw).detach().clone()
            self.text_aligner._folded_cache[key] = aligned
            return aligned
        return self.text_aligner(t0_raw)

    @torch.no_grad()
    def precache_dataset_prototypes(
        self,
        dataset_name: str,
        device: torch.device,
        class_names: Iterable[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        names = list(class_names) if class_names is not None else CLASS_NAMES[dataset_name]
        if self.text_mode == "internal_lora_softprompt" and names:
            assert self.internal_text is not None
            t_all = self.internal_text.encode_classes_batched(
                self.clipmodel,
                self.tokenizer_fn,
                dataset_name,
                names,
                self.text_levels,
                device,
            )
            out: dict[str, torch.Tensor] = {}
            for idx, cls in enumerate(names):
                t_c = t_all[idx].detach().clone()
                self.internal_text._eval_cache[(dataset_name, cls)] = t_c
                out[cls] = t_c
            if self.ortho_seg_diff or self.ortho_det_diff or self.det_tri_evidence:
                for cls in names:
                    self._get_or_compute_raw_t0(dataset_name, cls, device)
            return out
        return {cls: self.build_class_t0(dataset_name, cls, device) for cls in names}

    def _run_resblock(
        self,
        block: nn.Module,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        *,
        return_vv_delta: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if (
            self.training
            and torch.is_grad_enabled()
            and self.image_encoder.transformer.grad_checkpointing
            and not torch.jit.is_scripting()
        ):
            def _ckpt_fn(_x: torch.Tensor):
                return forward_resblock_fp32_attn(
                    block,
                    _x,
                    attn_mask=attn_mask,
                    need_weights=False,
                    return_vv_delta=return_vv_delta,
                )

            out = checkpoint(_ckpt_fn, x, use_reentrant=False)
            return (out[0], out[2]) if return_vv_delta else out[0]
        out = forward_resblock_fp32_attn(
            block,
            x,
            attn_mask=attn_mask,
            need_weights=False,
            return_vv_delta=return_vv_delta,
        )
        return (out[0], out[2]) if return_vv_delta else out[0]

    def _apply_dw_stage(self, stage_idx: int, patch_grid: torch.Tensor) -> torch.Tensor:
        """Apply DW-RepConvLoRA on unit-normalized tokens + smooth convex residual blend on [1369, B, 1024].

        At Step 0 (lora_B == 0), u == 0 identically so drift vs CLIP is exact 0.0.
        """
        orig_dtype = patch_grid.dtype
        with torch.autocast(device_type=patch_grid.device.type, enabled=False):
            t_fp32 = patch_grid.float()
            t_norm = t_fp32.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            u = self.dw_adapters[stage_idx](t_fp32 / t_norm)
            u_scaled = u / float(self.dw_trust_mu)
            u_sq = u_scaled.square().sum(dim=-1, keepdim=True)
            i_raw = self.m_i_w[stage_idx].i_w.float().to(device=t_fp32.device)
            if self.smooth_dw_gate:
                w_max = float(self.dw_max_w)
                i_pos = F.softplus(i_raw, beta=10.0)
                w = w_max * (i_pos / torch.sqrt(i_pos.square() + w_max * w_max))
            else:
                w = i_raw.clamp(0.0, float(self.dw_max_w))
            eff_decay = w * (u_sq / (1.0 + u_sq))
            scaled_adapt = t_norm * (u_scaled / torch.sqrt(1.0 + u_sq))
            out_fp32 = (1.0 - eff_decay) * t_fp32 + w * scaled_adapt
        return out_fp32.to(dtype=orig_dtype)

    def _project_seg_tokens(self, stage_idx: int, grid_lbd: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=grid_lbd.device.type, enabled=False):
            t_bnd = grid_lbd.permute(1, 0, 2).float()  # [B, 1369, 1024]
            seg_head = self.task_heads.seg_proj[stage_idx]
            if bool(getattr(seg_head, "post_ln_mode", self.post_ln_head_mode)):
                normed = seg_head(
                    t_bnd, out_ln=self.task_heads.seg_layer_norms[stage_idx]
                )
            else:
                proj = seg_head(t_bnd)
                normed = self.task_heads.seg_layer_norms[stage_idx](proj)
            return F.normalize(normed, dim=-1)

    def _project_det_tokens(self, stage_idx: int, grid_lbd: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=grid_lbd.device.type, enabled=False):
            t_bnd = grid_lbd.permute(1, 0, 2).float()  # [B, 1369, 1024]
            if self.post_ln_head_mode:
                return self.task_heads.det_proj[stage_idx](
                    t_bnd, out_ln=self.task_heads.det_layer_norms[stage_idx]
                )
            proj = self.task_heads.det_proj[stage_idx](t_bnd)
            return self.task_heads.det_layer_norms[stage_idx](proj)

    def _project_frozen_clip_tokens(self, tokens_bnd: torch.Tensor) -> torch.Tensor:
        """Project [B, K, 1024] tokens through frozen CLIP ln_post + visual.proj without touching trainable heads."""
        with torch.amp.autocast(device_type=tokens_bnd.device.type, enabled=False):
            x_f = tokens_bnd.float()
            h = F.layer_norm(
                x_f,
                (x_f.shape[-1],),
                self.image_encoder.ln_post.weight.detach().float().to(device=x_f.device),
                self.image_encoder.ln_post.bias.detach().float().to(device=x_f.device),
                float(getattr(self.image_encoder.ln_post, "eps", 1e-5)),
            )
            proj = h @ self.image_encoder.proj.detach().float().to(device=x_f.device)
            return F.normalize(proj, dim=-1)

    def _detect_dynamic_sinks(
        self,
        dense_lbd: torch.Tensor,
        rough_risk: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return identify_norm_sink_tokens(
            dense_lbd.permute(1, 0, 2),
            risk=rough_risk,
            num_sinks=self.num_sinks,
            ratio_threshold=self.sink_ratio_threshold,
            max_sinks=self.max_sinks,
            extreme_norm_ratio=SINK_EXTREME_NORM_RATIO,
            neighbor_ratio_threshold=self.sink_neighbor_ratio,
            max_cos_incoherence=SINK_MAX_COS_INCOHERENCE,
            max_nbr_cos_incoherence=SINK_MAX_NBR_COS_INCOHERENCE,
        )

    def _detect_dynamic_sinks_fast(
        self,
        dense_lbd: torch.Tensor,
        risk_stage_idx: int | None,
        t0_risk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-circularity Sink-V7 detection (cosine incoherence vs valid neighbors; no rough_risk loop)."""
        tokens_bnd = dense_lbd.permute(1, 0, 2)  # [B, N, 1024]
        if self.sink_ratio_threshold is None:
            pre_seg = (
                self._project_seg_tokens(risk_stage_idx, dense_lbd)
                if risk_stage_idx is not None
                else self._project_frozen_clip_tokens(tokens_bnd)
            )
            rough_logits = torch.matmul(10.0 * pre_seg.float(), t0_risk.float())
            rough_risk = F.softmax(rough_logits, dim=-1)[..., 1]
            return self._detect_dynamic_sinks(dense_lbd, rough_risk)
        return self._detect_dynamic_sinks(dense_lbd, rough_risk=None)

    _detect_dynamic_sinks_fast._is_default_sink_detector = True

    def _apply_pruning_tier(
        self,
        *,
        cls_cur: torch.Tensor,
        vit_grid: torch.Tensor,
        priority_scores: torch.Tensor,
        sink_mask: torch.Tensor,
        keep_count: int,
        candidate_mask: torch.Tensor | None,
        num_heads: int,
    ):
        bsz = vit_grid.shape[1]
        if keep_count < self.num_patches:
            keep_idx, keep_mask = select_keep_indices(
                priority_scores, sink_mask, keep_count, candidate_mask=candidate_mask
            )
            x, bg_counts, cluster_masks = gather_tokens_with_bg_clusters(
                cls_cur,
                vit_grid,
                keep_idx,
                keep_mask,
                sink_mask,
                n_bg_clusters=self.n_bg_clusters,
                bg_cluster_mode=self.bg_cluster_mode,
            )
            n_bg = int(bg_counts.shape[1])
            sink_key_mask = None
            if self.mask_sinks_in_sparse_attn:
                sink_key_mask = torch.gather(sink_mask, dim=1, index=keep_idx)
            attn_mask = build_proportional_attn_mask_batched(
                x.shape[0],
                bg_counts,
                num_heads=num_heads,
                sink_key_mask=sink_key_mask,
                device=x.device,
                dtype=torch.float32,
                expand_heads=False,
            )
            prev_merged_bg = x[-n_bg:] if n_bg > 0 else None
            return (
                x,
                attn_mask,
                keep_idx,
                keep_mask,
                n_bg,
                prev_merged_bg,
                cluster_masks,
                int(keep_count),
                bg_counts.sum(),
            )
        x = torch.cat([cls_cur, vit_grid], dim=0)
        return x, None, None, None, 0, None, None, self.num_patches, 0

    def forward_visual_and_prototypes(
        self,
        images: torch.Tensor,
        t0_batch: torch.Tensor,
        *,
        force_dense: bool = False,
    ) -> dict:
        """Run Two-Tier Sink-Safe Sparse-ViT visual backbone (Native BF16 on CUDA) + Stage-1 prototypes."""
        use_cuda_bf16 = (
            images.device.type == "cuda"
            and (not torch.is_autocast_enabled())
            and native_bf16_supported(images.device)
        )
        def _bf16_ctx():
            return (
                torch.amp.autocast(device_type=images.device.type, dtype=torch.bfloat16)
                if use_cuda_bf16
                else contextlib.nullcontext()
            )

        with _bf16_ctx():
            x = self.image_encoder.conv1(images)
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            bsz = x.shape[0]
            cls_tok = self.image_encoder.class_embedding.to(x.dtype) + torch.zeros(
                bsz, 1, x.shape[-1], dtype=x.dtype, device=x.device
            )
            x = torch.cat([cls_tok, x], dim=1)
            x = x + self.image_encoder.positional_embedding.to(x.dtype)
            x = self.image_encoder.patch_dropout(x)
            x = self.image_encoder.ln_pre(x)
            x = x.permute(1, 0, 2)  # [1370, B, 1024]

        r1, r2 = (1.0, 1.0) if force_dense else self.keep_ratios
        is_dense_run = float(r1) >= 1.0 and float(r2) >= 1.0
        need_proto_stats = bool(self.use_protocops or self.use_vlad or not is_dense_run)
        level_to_stage = {lvl: idx for idx, lvl in enumerate(self.image_levels)}
        num_heads = int(self.image_encoder.transformer.resblocks[0].attn.num_heads)
        p1_layer, p2_layer = self.pruning_layers

        carry_grid: torch.Tensor | None = None
        active_keep_indices: torch.Tensor | None = None
        active_keep_mask: torch.Tensor | None = None
        active_n_bg: int = 0
        prev_merged_bg: torch.Tensor | None = None
        active_cluster_masks: torch.Tensor | None = None
        attn_mask: torch.Tensor | None = None

        sink_mask: torch.Tensor | None = None
        active_sink_mask: torch.Tensor | None = None
        cumulative_sink_mask: torch.Tensor | None = None
        priority_scores: torch.Tensor | None = None
        stage1_stats: dict[str, torch.Tensor] | None = None
        proto_patch_tokens: torch.Tensor | None = None
        proto_sink_mask: torch.Tensor | None = None
        w_dust: torch.Tensor | None = None
        z_vlad: torch.Tensor | None = None
        r_vlad_01: torch.Tensor | None = None
        stage_seg_tokens: list[torch.Tensor] = []
        stage_det_raw: list[torch.Tensor] = []
        stage_sink_masks: list[torch.Tensor] = []
        frozen_seg_tokens_24: torch.Tensor | None = None
        ckpt_layers: list[str] = []
        ckpt_sink_counts_t: list[torch.Tensor] = []
        tokens_per_block: list[int] = []
        sinks_per_checkpoint: dict[str, int] = {}
        pruning_meta: dict = {
            "n_total_patches": self.num_patches,
            "pruning_layers": [p1_layer, p2_layer],
            "tokens_per_block": tokens_per_block,
            "sinks_per_checkpoint": sinks_per_checkpoint,
        }
        _sink_fn = getattr(type(self)._detect_dynamic_sinks_fast, "__func__", type(self)._detect_dynamic_sinks_fast)
        unpatched_sink_fn = bool(getattr(_sink_fn, "_is_default_sink_detector", False)) and (
            self.sink_ratio_threshold is not None
        )

        z_vv_grid: torch.Tensor | None = None
        start_dual19 = int(self.image_levels[-2]) if len(self.image_levels) >= 2 else int(self.image_levels[0])
        start_dual13 = int(self.image_levels[0])

        for layer_idx in range(24):
            block = self.image_encoder.transformer.resblocks[layer_idx]
            tokens_per_block.append(int(x.shape[0]))
            layer_num = layer_idx + 1
            is_stage_lvl = layer_num in level_to_stage
            is_prune_1 = (layer_num == p1_layer)
            is_prune_2 = (layer_num == p2_layer and p2_layer < 24 and p2_layer > p1_layer)

            need_vv_block = False
            is_hybrid19 = bool(self.use_vv_seg and self.vv_mode == "hybrid19")
            if self.use_vv_seg:
                if self.vv_mode == "hybrid19":
                    need_vv_block = bool(layer_num >= 19)
                elif self.vv_mode == "tap":
                    need_vv_block = bool(is_stage_lvl)
                elif self.vv_mode == "dual19":
                    need_vv_block = bool(is_stage_lvl or layer_num >= start_dual19)
                else:  # dual13
                    need_vv_block = bool(is_stage_lvl or layer_num >= start_dual13)

            block_ctx = torch.no_grad() if (self.use_vv_seg and not is_hybrid19) else contextlib.nullcontext()
            with _bf16_ctx(), block_ctx:
                if need_vv_block:
                    x, vv_delta = self._run_resblock(block, x, attn_mask, return_vv_delta=True)
                else:
                    x = self._run_resblock(block, x, attn_mask, return_vv_delta=False)
                    vv_delta = None

            vv_stage_raw: torch.Tensor | None = None
            if vv_delta is not None:
                if active_keep_indices is not None:
                    sparse_vv = vv_delta[1:-active_n_bg] if active_n_bg > 0 else vv_delta[1:]
                    zero_vv_base = torch.zeros(
                        (self.num_patches, sparse_vv.shape[1], sparse_vv.shape[2]),
                        dtype=sparse_vv.dtype,
                        device=sparse_vv.device,
                    )
                    vv_patch_delta = scatter_carry_forward_grid(zero_vv_base, sparse_vv, active_keep_indices)
                else:
                    vv_patch_delta = vv_delta[1:]

                if self.vv_mode == "hybrid19":
                    if layer_num == 19:
                        z_vv_grid = vv_patch_delta.clone()
                        vv_stage_raw = z_vv_grid
                    elif layer_num > 19:
                        assert z_vv_grid is not None
                        z_vv_grid = z_vv_grid + vv_patch_delta
                        vv_stage_raw = z_vv_grid
                elif self.vv_mode == "tap":
                    vv_stage_raw = vv_patch_delta
                elif self.vv_mode == "dual19":
                    if layer_num < start_dual19:
                        vv_stage_raw = vv_patch_delta
                    elif layer_num == start_dual19:
                        z_vv_grid = vv_patch_delta.clone()
                        vv_stage_raw = z_vv_grid
                    else:
                        assert z_vv_grid is not None
                        z_vv_grid = z_vv_grid + vv_patch_delta
                        vv_stage_raw = z_vv_grid
                else:  # dual13
                    if layer_num <= start_dual13:
                        if layer_num == start_dual13:
                            z_vv_grid = vv_patch_delta.clone()
                            vv_stage_raw = z_vv_grid
                    else:
                        assert z_vv_grid is not None
                        z_vv_grid = z_vv_grid + vv_patch_delta
                        vv_stage_raw = z_vv_grid

            if not (is_stage_lvl or is_prune_1 or is_prune_2 or (self.use_peer_centering and layer_num == 24)):
                continue

            cls_cur = x[0:1]

            # Reconstruct dense 37x37 grid via Carry-Forward (+ optional merged_bg delta propagation)
            if active_keep_indices is not None:
                if self.propagate_merged_bg and active_n_bg > 0 and prev_merged_bg is not None:
                    carry_grid = propagate_merged_bg_delta(
                        carry_grid,
                        prev_merged_bg,
                        x[-active_n_bg:],
                        active_keep_mask,
                        active_sink_mask,
                        cluster_masks=active_cluster_masks,
                    )
                sparse_patches = x[1:-active_n_bg] if active_n_bg > 0 else x[1:]
                dense_in = scatter_carry_forward_grid(carry_grid, sparse_patches, active_keep_indices)
            else:
                dense_in = x[1:]

            if self.use_peer_centering and layer_num == 24:
                with torch.no_grad(), torch.amp.autocast(device_type=dense_in.device.type, enabled=False):
                    frozen_seg_tokens_24 = self._project_frozen_clip_tokens(dense_in.permute(1, 0, 2))

            # Sink-V7 single-pass geometry + sync-free persistence verification
            risk_stage_idx = level_to_stage[layer_num] if is_stage_lvl else None
            t0_risk = t0_batch[:, risk_stage_idx] if risk_stage_idx is not None else t0_batch[:, -1]
            with torch.no_grad(), torch.amp.autocast(device_type=dense_in.device.type, enabled=False):
                if unpatched_sink_fn:
                    geom_cur = _compute_sink_v7_geometry(
                        dense_in.permute(1, 0, 2),
                        ratio_threshold=float(self.sink_ratio_threshold),
                        neighbor_ratio_threshold=float(self.sink_neighbor_ratio),
                        extreme_norm_ratio=float(SINK_EXTREME_NORM_RATIO),
                        max_cos_incoherence=float(SINK_MAX_COS_INCOHERENCE),
                        max_nbr_cos_incoherence=float(SINK_MAX_NBR_COS_INCOHERENCE),
                    )
                    _, raw_cur_sink_mask = select_sinks_from_geometry(
                        geom_cur,
                        risk=None,
                        max_sinks=int(self.max_sinks),
                        extreme_norm_ratio=float(SINK_EXTREME_NORM_RATIO),
                        trim_indices=False,
                    )
                    norms_cur, med_cur, _, iso_cur, inc_cur = geom_cur
                else:
                    _, raw_cur_sink_mask = self._detect_dynamic_sinks_fast(dense_in, risk_stage_idx, t0_risk)
                    norms_cur, med_cur, _, iso_cur, inc_cur = _compute_sink_v7_geometry(
                        dense_in.permute(1, 0, 2),
                        ratio_threshold=self.sink_ratio_threshold or SINK_RATIO_THRESHOLD,
                        neighbor_ratio_threshold=self.sink_neighbor_ratio,
                        extreme_norm_ratio=SINK_EXTREME_NORM_RATIO,
                        max_cos_incoherence=SINK_MAX_COS_INCOHERENCE,
                        max_nbr_cos_incoherence=SINK_MAX_NBR_COS_INCOHERENCE,
                    )
                if cumulative_sink_mask is not None:
                    persisting = cumulative_sink_mask & (norms_cur >= (2.5 * med_cur)) & iso_cur & inc_cur
                    stage_cur_sink_mask = raw_cur_sink_mask | persisting
                    cum_sink_mask = stage_cur_sink_mask | cumulative_sink_mask
                else:
                    stage_cur_sink_mask = raw_cur_sink_mask
                    cum_sink_mask = stage_cur_sink_mask
                cumulative_sink_mask = cum_sink_mask
            sink_mask = cum_sink_mask
            ckpt_layers.append(str(layer_num))
            ckpt_sink_counts_t.append(stage_cur_sink_mask.sum())

            if is_stage_lvl:
                stage_idx = level_to_stage[layer_num]
                # All downstream consumers at this layer use unified stage_cur_sink_mask
                if self.use_vv_seg and self.vv_mode == "hybrid19":
                    dense_for_dw = inpaint_sink_tokens_3x3(
                        dense_in.permute(1, 0, 2), stage_cur_sink_mask, renormalize=False
                    ).permute(1, 0, 2).contiguous()
                    grid_out = self._apply_dw_stage(stage_idx, dense_for_dw)
                    carry_grid = grid_out
                    vit_grid = torch.where(stage_cur_sink_mask.T.unsqueeze(-1), dense_in.to(grid_out.dtype), grid_out)
                    if stage_idx == self.n_groups - 1:
                        assert vv_stage_raw is not None
                        vv_clean = inpaint_sink_tokens_3x3(
                            vv_stage_raw.permute(1, 0, 2), stage_cur_sink_mask, renormalize=False
                        ).permute(1, 0, 2).contiguous()
                        seg_raw = self._project_seg_tokens(stage_idx, vv_clean)
                    else:
                        seg_raw = self._project_seg_tokens(stage_idx, grid_out)
                    seg_clean = inpaint_sink_tokens_3x3(seg_raw, stage_cur_sink_mask, renormalize=True)
                    stage_seg_tokens.append(seg_clean)
                    stage_det_raw.append(self._project_det_tokens(stage_idx, grid_out))
                    stage_sink_masks.append(stage_cur_sink_mask)
                elif self.use_vv_seg:
                    assert vv_stage_raw is not None
                    vv_for_dw = inpaint_sink_tokens_3x3(
                        vv_stage_raw.permute(1, 0, 2), stage_cur_sink_mask, renormalize=False
                    ).permute(1, 0, 2).contiguous()
                    seg_grid = self._apply_dw_stage(stage_idx, vv_for_dw)
                    seg_raw = self._project_seg_tokens(stage_idx, seg_grid)
                    seg_clean = inpaint_sink_tokens_3x3(seg_raw, stage_cur_sink_mask, renormalize=True)
                    stage_seg_tokens.append(seg_clean)

                    dense_for_det = inpaint_sink_tokens_3x3(
                        dense_in.permute(1, 0, 2), stage_cur_sink_mask, renormalize=False
                    ).permute(1, 0, 2).contiguous()
                    stage_det_raw.append(self._project_det_tokens(stage_idx, dense_for_det))
                    carry_grid = dense_in
                    vit_grid = dense_in
                    stage_sink_masks.append(stage_cur_sink_mask)
                else:
                    dense_for_dw = inpaint_sink_tokens_3x3(
                        dense_in.permute(1, 0, 2), stage_cur_sink_mask, renormalize=False
                    ).permute(1, 0, 2).contiguous()
                    grid_out = self._apply_dw_stage(stage_idx, dense_for_dw)
                    carry_grid = grid_out
                    vit_grid = torch.where(stage_cur_sink_mask.T.unsqueeze(-1), dense_in.to(grid_out.dtype), grid_out)

                    seg_raw = self._project_seg_tokens(stage_idx, grid_out)
                    seg_clean = inpaint_sink_tokens_3x3(seg_raw, stage_cur_sink_mask, renormalize=True)
                    stage_seg_tokens.append(seg_clean)
                    stage_det_raw.append(self._project_det_tokens(stage_idx, grid_out))
                    stage_sink_masks.append(stage_cur_sink_mask)
            else:
                vit_grid = dense_in
                carry_grid = dense_in

            if is_prune_1 and need_proto_stats:
                t0_proto = t0_batch[:, -1]
                if is_stage_lvl:
                    seg_for_proto = stage_seg_tokens[-1]
                    proto_s_mask = stage_cur_sink_mask
                else:
                    seg_raw_p1 = self._project_frozen_clip_tokens(vit_grid.permute(1, 0, 2))
                    proto_s_mask = stage_cur_sink_mask
                    seg_for_proto = inpaint_sink_tokens_3x3(seg_raw_p1, proto_s_mask, renormalize=True)
                w_dust = compute_soft_dustbin_weights(seg_for_proto, proto_s_mask, grid_side=self.grid_side)
                stage1_stats = extract_stage1_prototypes(seg_for_proto, t0_proto, proto_s_mask, w_dust=w_dust)
                if self.use_vlad or not is_dense_run:
                    z_vlad, r_vlad_01 = compute_normal_bank_vlad_residual(
                        vit_grid.permute(1, 0, 2),
                        stage_cur_sink_mask,
                        stage1_stats["risk"],
                        w_dust=w_dust,
                        n_clusters=4,
                        safe_fraction=0.75,
                        n_iters=3,
                        grid_side=self.grid_side,
                    )
                else:
                    z_vlad, r_vlad_01 = None, None
                proto_patch_tokens = seg_for_proto
                proto_sink_mask = proto_s_mask
                if r1 < 1.0 or r2 < 1.0:
                    d_glob_p1 = compute_prop2_variance_scores(vit_grid.permute(1, 0, 2), stage_cur_sink_mask, w_dust=w_dust)
                    r_v = r_vlad_01 if r_vlad_01 is not None else stage1_stats["risk"].detach().float() * 0.0
                    combined_p1 = 0.4 * d_glob_p1 + 0.4 * stage1_stats["risk"].detach().float() + 0.2 * r_v
                    priority_scores = score_patches_for_pruning(combined_p1, grid_side=self.grid_side)

            if is_prune_2 and not is_dense_run:
                if stage1_stats is None or r_vlad_01 is None:
                    t0_proto = t0_batch[:, -1]
                    if is_stage_lvl:
                        seg_for_proto = stage_seg_tokens[-1]
                        proto_s_mask = stage_cur_sink_mask
                    else:
                        seg_raw_p2 = self._project_frozen_clip_tokens(vit_grid.permute(1, 0, 2))
                        proto_s_mask = stage_cur_sink_mask
                        seg_for_proto = inpaint_sink_tokens_3x3(seg_raw_p2, proto_s_mask, renormalize=True)
                    w_dust = compute_soft_dustbin_weights(seg_for_proto, proto_s_mask, grid_side=self.grid_side)
                    stage1_stats = extract_stage1_prototypes(seg_for_proto, t0_proto, proto_s_mask, w_dust=w_dust)
                    z_vlad, r_vlad_01 = compute_normal_bank_vlad_residual(
                        vit_grid.permute(1, 0, 2),
                        stage_cur_sink_mask,
                        stage1_stats["risk"],
                        w_dust=w_dust,
                        n_clusters=4,
                        safe_fraction=0.75,
                        n_iters=3,
                        grid_side=self.grid_side,
                    )
                    proto_patch_tokens = seg_for_proto
                    proto_sink_mask = proto_s_mask
                d_glob_p2 = compute_prop2_variance_scores(vit_grid.permute(1, 0, 2), stage_cur_sink_mask, w_dust=w_dust)
                combined_p2 = 0.4 * d_glob_p2 + 0.4 * stage1_stats["risk"].detach().float() + 0.2 * r_vlad_01
                priority_scores = score_patches_for_pruning(combined_p2, grid_side=self.grid_side)

            # Apply pruning transitions ONLY when r1 < 1.0 or r2 < 1.0 (skip completely on Dense BF16 path)
            if not is_dense_run:
                tier2_sink_mask = cum_sink_mask if is_prune_2 else stage_cur_sink_mask
                if is_prune_1:
                    k1_raw = min(int(round(r1 * self.num_patches)), self.num_patches)
                    if k1_raw <= int(self.max_sinks) * 3:
                        max_sinks_t1 = int(tier2_sink_mask.sum(dim=1).max().item()) if tier2_sink_mask.numel() > 0 else 0
                        k1 = min(max(k1_raw, max_sinks_t1 + 1), self.num_patches)
                    else:
                        k1 = k1_raw
                    (
                        x,
                        attn_mask,
                        active_keep_indices,
                        active_keep_mask,
                        active_n_bg,
                        prev_merged_bg,
                        active_cluster_masks,
                        kept1,
                        merged1,
                    ) = self._apply_pruning_tier(
                        cls_cur=cls_cur,
                        vit_grid=vit_grid,
                        priority_scores=priority_scores,
                        sink_mask=stage_cur_sink_mask,
                        keep_count=k1,
                        candidate_mask=None,
                        num_heads=num_heads,
                    )
                    active_sink_mask = stage_cur_sink_mask
                    pruning_meta["tier1_kept"] = kept1
                    pruning_meta["tier1_merged_bg"] = merged1
                elif is_prune_2:
                    k2_raw = int(round(r2 * self.num_patches))
                    if active_keep_indices is not None:
                        k2_raw = min(k2_raw, active_keep_indices.shape[1])
                    k2_raw = min(k2_raw, self.num_patches)
                    if k2_raw <= int(self.max_sinks) * 4:
                        max_sinks_t2 = int(tier2_sink_mask.sum(dim=1).max().item()) if tier2_sink_mask.numel() > 0 else 0
                        k2 = min(max(k2_raw, max_sinks_t2 + 1), self.num_patches)
                    else:
                        k2 = k2_raw
                    (
                        x,
                        attn_mask,
                        active_keep_indices,
                        active_keep_mask,
                        active_n_bg,
                        prev_merged_bg,
                        active_cluster_masks,
                        kept2,
                        merged2,
                    ) = self._apply_pruning_tier(
                        cls_cur=cls_cur,
                        vit_grid=vit_grid,
                        priority_scores=priority_scores,
                        sink_mask=tier2_sink_mask,
                        keep_count=k2,
                        candidate_mask=active_keep_mask,
                        num_heads=num_heads,
                    )
                    active_sink_mask = tier2_sink_mask
                    pruning_meta["tier2_kept"] = kept2
                    pruning_meta["tier2_merged_bg"] = merged2
                elif layer_num < 24:
                    if active_keep_indices is not None:
                        # Pass full cum_sink_mask so pruned historical sinks never leak into merged_bg (P1-1 fix)
                        x, bg_counts, active_cluster_masks = gather_tokens_with_bg_clusters(
                            cls_cur,
                            vit_grid,
                            active_keep_indices,
                            active_keep_mask,
                            cum_sink_mask,
                            n_bg_clusters=self.n_bg_clusters,
                            bg_cluster_mode=self.bg_cluster_mode,
                        )
                        active_sink_mask = cum_sink_mask
                        active_n_bg = int(bg_counts.shape[1])
                        prev_merged_bg = x[-active_n_bg:] if active_n_bg > 0 else None
                        sink_key_mask = (
                            torch.gather(cum_sink_mask, dim=1, index=active_keep_indices)
                            if self.mask_sinks_in_sparse_attn
                            else None
                        )
                        attn_mask = build_proportional_attn_mask_batched(
                            x.shape[0],
                            bg_counts,
                            num_heads=num_heads,
                            sink_key_mask=sink_key_mask,
                            device=x.device,
                            dtype=torch.float32,
                            expand_heads=False,
                        )
                    else:
                        x = torch.cat([cls_cur, vit_grid], dim=0)
                        attn_mask = None
            elif layer_num < 24:
                x = torch.cat([cls_cur, vit_grid], dim=0)
                attn_mask = None

        # Single deferred CPU sync after Block 24 for checkpoint sink counts, merged counts & tight sink_indices
        if ckpt_sink_counts_t:
            counts_vals = torch.stack(ckpt_sink_counts_t).cpu().tolist()
            for lbl, cnt_val in zip(ckpt_layers, counts_vals):
                sinks_per_checkpoint[lbl] = int(cnt_val)
        for mk in ("tier1_merged_bg", "tier2_merged_bg"):
            if mk in pruning_meta and isinstance(pruning_meta[mk], torch.Tensor):
                pruning_meta[mk] = int(pruning_meta[mk].item() // max(bsz, 1))
        if sink_mask is not None and sink_mask.numel() > 0:
            max_sinks_final = int(sink_mask.sum(dim=1).max().item())
            if max_sinks_final == 0:
                sink_indices = torch.empty((bsz, 0), dtype=torch.long, device=sink_mask.device)
            else:
                vals_top, idx_top = torch.topk(sink_mask.float(), k=max_sinks_final, dim=1)
                sink_indices = torch.where(vals_top > 0.5, idx_top, torch.full_like(idx_top, -1))
        else:
            sink_indices = torch.empty((bsz, 0), dtype=torch.long, device=images.device)

        if w_dust is None:
            w_dust = compute_soft_dustbin_weights(stage_seg_tokens[-1], stage_sink_masks[-1], grid_side=self.grid_side)

        if need_proto_stats and stage1_stats is None:
            proto_patch_tokens = stage_seg_tokens[-1]
            proto_sink_mask = stage_sink_masks[-1]
            stage1_stats = extract_stage1_prototypes(proto_patch_tokens, t0_batch[:, -1], proto_sink_mask, w_dust=w_dust)
            if self.use_vlad:
                z_vlad, r_vlad_01 = compute_normal_bank_vlad_residual(
                    proto_patch_tokens,
                    proto_sink_mask,
                    stage1_stats["risk"],
                    w_dust=w_dust,
                    n_clusters=4,
                    safe_fraction=0.75,
                    n_iters=3,
                    grid_side=self.grid_side,
                )

        with torch.no_grad():
            cls_token_24 = self._project_frozen_clip_tokens(x[0])

        return {
            "seg_tokens": stage_seg_tokens,
            "det_tokens_raw": stage_det_raw,
            "stage_sink_masks": stage_sink_masks,
            "sink_indices": sink_indices,
            "sink_mask": sink_mask,
            "proto_patch_tokens": proto_patch_tokens,
            "proto_sink_mask": proto_sink_mask,
            "stage1_stats": stage1_stats,
            "w_dust": w_dust,
            "z_vlad": z_vlad,
            "r_vlad_01": r_vlad_01,
            "pruning_meta": pruning_meta,
            "cls_token_24": cls_token_24,
            "frozen_seg_tokens_24": frozen_seg_tokens_24,
        }

    @staticmethod
    def _normalize_ortho_axis(
        diff: torch.Tensor,
        t0_bar: torch.Tensor | None,
        *,
        ortho: bool,
        eps_delta: float,
    ) -> torch.Tensor:
        """Project out carrier t0_bar (if enabled) and normalize diff with optional Tikhonov damping."""
        d = diff.float()
        if ortho and t0_bar is not None:
            tb = t0_bar.float()
            d = d - (d * tb).sum(dim=-1, keepdim=True) * tb
        delta_val = float(eps_delta)
        if delta_val > 0.0:
            return d / torch.sqrt(d.square().sum(dim=-1, keepdim=True) + delta_val * delta_val)
        return F.normalize(d, dim=-1, eps=1e-6)

    def _get_peer_excl_mask(self, h: int, w: int, radius: int, device: torch.device) -> torch.Tensor:
        """Cached [N, N] spatial Chebyshev-box exclusion mask for non-local peer centering."""
        key = (int(h), int(w), int(radius), str(device))
        cached = self._peer_excl_mask_cache.get(key)
        if cached is not None:
            return cached
        coords = torch.stack(
            torch.meshgrid(
                torch.arange(h, device=device),
                torch.arange(w, device=device),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(-1, 2)  # [N, 2]
        dist = (coords[:, None, :] - coords[None, :, :]).abs().amax(dim=-1)
        excl = dist <= int(radius)
        self._peer_excl_mask_cache[key] = excl
        return excl

    def _apply_nonlocal_peer_centering(
        self,
        cos_g: torch.Tensor,
        u_frozen: torch.Tensor,
        sink_mask: torch.Tensor | None = None,
        *,
        calib_scale: torch.Tensor | float | None = None,
        calib_bias: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Causal per-image 0-param non-local frozen-CLIP peer baseline subtraction."""
        bsz, n_tok = cos_g.shape
        if n_tok <= 1:
            return cos_g
        side = int(round(math.sqrt(n_tok)))
        if side * side == n_tok:
            excl_spatial = self._get_peer_excl_mask(side, side, self.peer_excl_radius, cos_g.device)
        else:
            excl_spatial = torch.eye(n_tok, dtype=torch.bool, device=cos_g.device)
        excl_bn = excl_spatial.unsqueeze(0).expand(bsz, n_tok, n_tok).clone()
        if sink_mask is not None:
            s_mask = sink_mask.bool().to(device=cos_g.device)
            excl_bn = excl_bn | s_mask.unsqueeze(1)
        all_masked_rows = excl_bn.all(dim=-1)  # [B, N]
        if bool(all_masked_rows.any()):
            # Unmask dummy entries for numerical safety in softmax, then zero penalty below (never re-admit sinks)
            excl_bn = excl_bn.masked_fill(all_masked_rows.unsqueeze(-1), False)

        with torch.no_grad():
            u_f = F.normalize(u_frozen.float(), dim=-1, eps=1e-6)
            sim = torch.bmm(u_f, u_f.transpose(1, 2)).masked_fill(excl_bn, -1e4)
            k_eff = min(int(self.peer_topk), max(1, n_tok - 1))
            top_sim, top_idx = sim.topk(k=k_eff, dim=-1)
            w_peer = F.softmax(top_sim / float(self.peer_sim_temp), dim=-1)
            rho = (w_peer * top_sim).sum(dim=-1)
            cos_det = cos_g.detach().float()
            peer_scores = torch.gather(cos_det, 1, top_idx.reshape(bsz, -1)).reshape(bsz, n_tok, k_eff)
            if sink_mask is not None:
                valid_tok = ~sink_mask.bool().to(device=cos_g.device)
                cos_valid = cos_det.masked_fill(~valid_tok, float("nan"))
                mu_0_valid = torch.nanmedian(cos_valid, dim=-1, keepdim=True).values
                mu_0 = torch.where(torch.isfinite(mu_0_valid), mu_0_valid, cos_det.median(dim=-1, keepdim=True).values)
            else:
                mu_0 = cos_det.median(dim=-1, keepdim=True).values
            gate = torch.sigmoid(12.0 * (rho - float(self.peer_sim_thresh)))
            if self.peer_mode == "q25_norm_gate":
                q_peer = torch.quantile(peer_scores, 0.25, dim=-1)
                if calib_scale is not None and calib_bias is not None:
                    sc_f = calib_scale.detach().float() if isinstance(calib_scale, torch.Tensor) else float(calib_scale)
                    bi_f = calib_bias.detach().float() if isinstance(calib_bias, torch.Tensor) else float(calib_bias)
                    if self.seg_logit_calib is not None and self.seg_logit_calib.threshold_centered:
                        p_peer = torch.sigmoid(sc_f * (q_peer - bi_f))
                    else:
                        p_peer = torch.sigmoid(sc_f * q_peer - bi_f)
                    norm_gate = 1.0 - p_peer
                else:
                    norm_gate = 1.0
                penalty = float(self.peer_centering_weight) * gate * norm_gate * F.relu(q_peer - mu_0)
            else:
                mu_peer = (w_peer * peer_scores).sum(dim=-1)
                penalty = float(self.peer_centering_weight) * gate * F.relu(mu_peer - mu_0)
            if bool(all_masked_rows.any()):
                penalty = penalty.masked_fill(all_masked_rows, 0.0)
        return cos_g.float() - penalty

    def compute_stage_seg_logits(
        self,
        s_idx: int,
        seg_tok: torch.Tensor,
        fused_text: torch.Tensor | None,
        t0_bar: torch.Tensor | None = None,
        *,
        group_text: torch.Tensor | None = None,
        w_stage: torch.Tensor | None = None,
        t0_frozen_b: torch.Tensor | None = None,
        u_frozen: torch.Tensor | None = None,
        sink_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute [B, N, 2] patch-text logits via Unit-Axis, Gram-Schmidt Ortho-Diff, or legacy dot-product."""
        if self.ssdf:
            if group_text is None:
                raise ValueError("SSDF needs both text levels")
            with torch.amp.autocast(device_type=seg_tok.device.type, enabled=False):
                features = seg_tok.float()
                # Each state has its own simplex over the two text levels.
                weights = self.ssdf_gates[s_idx](features.mean(1)).reshape(-1, 2, 2).softmax(1)
                text = (group_text.float() * weights.unsqueeze(2)).sum(1)
                logits = (10.0 * features) @ text
                if self.use_peer_centering and u_frozen is not None:
                    margin = logits[..., 1] - logits[..., 0]
                    centered = self._apply_nonlocal_peer_centering(
                        margin, u_frozen, sink_mask, calib_scale=1., calib_bias=0.
                    )
                    logits = torch.stack((logits[..., 0], logits[..., 0] + centered), dim=-1)
                return logits
        assert fused_text is not None
        if self.unit_axis_seg_head and self.seg_logit_calib is not None:
            with torch.amp.autocast(device_type=seg_tok.device.type, enabled=False):
                if (
                    self.norm_before_dfg_fusion
                    and group_text is not None
                    and w_stage is not None
                ):
                    diff_all = group_text[..., 1].float() - group_text[..., 0].float()  # [B, G, 768]
                    t0_bar_all = (
                        F.normalize(t0_frozen_b[..., 0].float() + t0_frozen_b[..., 1].float(), dim=-1, eps=1e-6)
                        if (self.ortho_seg_diff and t0_frozen_b is not None)
                        else None
                    )
                    d_hat_all = self._normalize_ortho_axis(
                        diff_all,
                        t0_bar_all,
                        ortho=self.ortho_seg_diff,
                        eps_delta=self.unit_axis_eps_delta,
                    )
                    d_fused = torch.einsum("bg,bgd->bd", w_stage.float(), d_hat_all)
                    d_hat = F.normalize(d_fused, dim=-1, eps=1e-6)
                else:
                    diff = fused_text[..., 1].float() - fused_text[..., 0].float()
                    d_hat = self._normalize_ortho_axis(
                        diff,
                        t0_bar,
                        ortho=self.ortho_seg_diff,
                        eps_delta=self.unit_axis_eps_delta,
                    )
                s_g, b_g = self.seg_logit_calib.scale_and_bias(s_idx)
                cos_g = torch.einsum("bnd,bd->bn", seg_tok.float(), d_hat)
                if self.use_peer_centering and u_frozen is not None:
                    cos_g = self._apply_nonlocal_peer_centering(
                        cos_g,
                        u_frozen,
                        sink_mask=sink_mask,
                        calib_scale=s_g,
                        calib_bias=b_g,
                    )
                if self.seg_logit_calib.threshold_centered:
                    margin_g = s_g * (cos_g - b_g)
                else:
                    margin_g = s_g * cos_g - b_g
                return torch.stack([-0.5 * margin_g, 0.5 * margin_g], dim=-1)
        if self.ortho_seg_diff:
            diff = fused_text[..., 1].float() - fused_text[..., 0].float()  # [B, 768]
            if t0_bar is not None:
                tb = t0_bar.float()
                proj = (diff * tb).sum(dim=-1, keepdim=True)
                diff = diff - proj * tb
            margin = 10.0 * torch.einsum("bnd,bd->bn", seg_tok.float(), diff)
            if self.seg_prior_bias is not None:
                margin = margin - (2.0 * torch.sigmoid(self.seg_prior_bias.float().to(device=margin.device)))
            return torch.stack([-0.5 * margin, 0.5 * margin], dim=-1)
        return torch.matmul(10.0 * seg_tok.float(), fused_text.float())

    def decode_seg_logits_with_mode(self, stage_seg_logits, *, decoder_mode: str, test_mode: bool = True):
        # The decoder configuration is scalar. Share its weights without changing the live mode.
        decoder = copy.copy(self.decoder)
        if decoder_mode not in decoder.VALID_MODES:
            raise ValueError(f"Unsupported decoder mode {decoder_mode!r}")
        decoder.decoder_mode = decoder_mode
        return decoder(stage_seg_logits, img_size=self.img_size, test_mode=test_mode, return_probs=not test_mode)

    def forward_predict(
        self,
        images: torch.Tensor,
        *,
        dataset_name: str,
        class_names: list[str] | tuple[str, ...],
        test_mode: bool = False,
        force_dense: bool = False,
        return_aux: bool = False,
        precomputed_t0_batch: torch.Tensor | None = None,
        extra_decoder_modes: tuple[str, ...] | None = None,
    ):
        """End-to-end forward with 0 per-image eval Text Encoder calls and batched train internal TextLoRA+SoftPrompt."""
        device = images.device
        hard_text_u: torch.Tensor | None = None
        soft_text_u: torch.Tensor | None = None
        t0_raw_batch: torch.Tensor | None = None

        unique_cls: list[str] | None = None
        if precomputed_t0_batch is not None:
            t0_batch = precomputed_t0_batch.to(device=device)
        elif self.text_mode == "internal_lora_softprompt":
            assert self.internal_text is not None
            if self.training:
                unique_cls = sorted(set(class_names))
                cls_to_idx = {c: i for i, c in enumerate(unique_cls)}
                main_u, hard_text_u, soft_text_u = self.internal_text.encode_classes_batched(
                    self.clipmodel,
                    self.tokenizer_fn,
                    dataset_name,
                    unique_cls,
                    self.text_levels,
                    device,
                    return_components=True,
                )
                idx_t = torch.tensor([cls_to_idx[c] for c in class_names], dtype=torch.long, device=device)
                t0_batch = main_u.index_select(0, idx_t)  # [B, G, 768, 2]
            else:
                t0_list = [self.build_class_t0(dataset_name, cls, device) for cls in class_names]
                t0_batch = torch.stack(t0_list, dim=0)  # [B, G, 768, 2]
        else:
            t0_raw_list = [self._get_or_compute_raw_t0(dataset_name, cls, device) for cls in class_names]
            t0_raw_batch = torch.stack(t0_raw_list, dim=0)  # [B, G, 768, 2]
            t0_list = [self.build_class_t0(dataset_name, cls, device) for cls in class_names]
            t0_batch = torch.stack(t0_list, dim=0)  # [B, G, 768, 2]

        vis = self.forward_visual_and_prototypes(images, t0_batch, force_dense=force_dense)
        s1 = vis["stage1_stats"]
        sink_mask = vis["sink_mask"]
        w_dust = vis["w_dust"]
        z_vlad = vis["z_vlad"] if self.use_vlad else None

        # M2 (optional ablation): Fixed LiteProtoCoPS conditional text synthesis
        if self.use_protocops and self.lite_protocops is not None and s1 is not None:
            main_text, synth_text = self.lite_protocops(
                t0_batch,
                s1["normal_proto"],
                s1["abnormal_proto"],
                s1["anom_confidence"],
                contrast_gap=s1["contrast_gap"],
                patch_tokens=vis["proto_patch_tokens"],
                sink_mask=vis["proto_sink_mask"],
                shuffle_delta=self.shuffle_protocops_delta,
            )  # [G, B, 768, 2]
        else:
            main_text = t0_batch.permute(1, 0, 2, 3).contiguous()
            synth_text = main_text
        group_text_b = main_text.permute(1, 0, 2, 3)  # [B, G, 768, 2]

        # M1c + M3: Dual-Simplex Query-Subspace DCS + Optional VLAD + Dustbin-Cleaned Positive Centered-GeM Det
        stage_seg_logits = []
        stage_det_logits = []
        bsz = images.shape[0]
        spatial_pool_w = (1.0 - w_dust.float()) if w_dust is not None else None
        if z_vlad is not None and s1 is not None:
            c_vlad_gate = (
                ((s1["anom_confidence"].float() - 0.35) / 0.35).clamp(0.05, 1.0)
                * ((s1["contrast_gap"].float() - 0.05) / 0.20).clamp(0.05, 1.0)
            ).view(bsz, 1)
        else:
            c_vlad_gate = None

        t0_frozen_b: torch.Tensor | None = None
        if self.ortho_seg_diff or self.ortho_det_diff or self.det_tri_evidence:
            t0_frozen_b = torch.stack(
                [self._get_or_compute_raw_t0(dataset_name, c, device) for c in class_names],
                dim=0,
            ).float()

        stage_det_patch_margins: list[torch.Tensor] = []
        for s_idx in range(self.n_groups):
            seg_tok = vis["seg_tokens"][s_idx]  # [B, 1369, 768]
            stage_sink = vis["stage_sink_masks"][s_idx]
            stage_non_sink = ~stage_sink
            fused_text, dfg_st = (None, {}) if self.ssdf else self.attn_gateway.forward_stage(
                s_idx, seg_tok, group_text_b, non_sink_mask=stage_non_sink, spatial_weights=spatial_pool_w,
            )
            t0_bar_s: torch.Tensor | None = None
            if not self.ssdf and self.ortho_seg_diff and t0_frozen_b is not None:
                w_st = dfg_st["w_stage"].float()  # [B, G]
                t0_bar_s = F.normalize(
                    torch.einsum("bg,bgd->bd", w_st, t0_frozen_b[..., 0] + t0_frozen_b[..., 1]),
                    dim=-1,
                    eps=1e-6,
                )
            seg_flat = self.compute_stage_seg_logits(
                s_idx,
                seg_tok,
                fused_text,
                t0_bar=t0_bar_s,
                group_text=(group_text_b if self.ssdf or self.norm_before_dfg_fusion else None),
                w_stage=(dfg_st.get("w_stage_grad", dfg_st.get("w_stage")) if self.norm_before_dfg_fusion else None),
                t0_frozen_b=(t0_frozen_b if self.norm_before_dfg_fusion else None),
                u_frozen=vis.get("frozen_seg_tokens_24"),
                sink_mask=stage_sink,
            )  # [B, 1369, 2]
            if z_vlad is not None and c_vlad_gate is not None and self.vpr_gates.vlad_raw_gamma is not None:
                vlad_gamma_s = 0.75 * torch.tanh(self.vpr_gates.vlad_raw_gamma[s_idx].float())
                vlad_delta = vlad_gamma_s * c_vlad_gate * z_vlad
                vlad_shift = torch.stack([torch.zeros_like(vlad_delta), vlad_delta], dim=-1)
                seg_flat = seg_flat + vlad_shift
            stage_seg_logits.append(
                seg_flat.permute(0, 2, 1).view(bsz, 2, self.grid_side, self.grid_side)
            )

            seg_for_det = (
                seg_flat.detach()
                if (self.det_seg_attn_tau > 0.0 or self.det_gem_on_seg)
                else None
            )
            if self.unit_axis_det_head and self.det_logit_calib is not None:
                t0_bar_det_s = (
                    F.normalize(
                        t0_frozen_b[:, s_idx, :, 0] + t0_frozen_b[:, s_idx, :, 1],
                        dim=-1,
                        eps=1e-6,
                    )
                    if (self.ortho_det_diff and t0_frozen_b is not None)
                    else None
                )
                s_det, b_det = self.det_logit_calib.scale_and_bias(s_idx)
                det_logit, det_patch_m = dustbin_cleaned_dual_gem_det_logits(
                    vis["det_tokens_raw"][s_idx],
                    main_text[s_idx],
                    stage_sink,
                    w_dust,
                    self.det_logit_scale,
                    self.vpr_gates.gem_raw_p[s_idx],
                    self.vpr_gates.gem_raw_beta[s_idx],
                    grid_side=self.grid_side,
                    unit_axis=True,
                    ortho_diff=self.ortho_det_diff,
                    t0_bar=t0_bar_det_s,
                    unit_axis_eps_delta=self.unit_axis_eps_delta,
                    logit_scale_t=s_det,
                    logit_bias_t=b_det,
                    gem_beta_max=self.det_gem_beta_max,
                    gem_beta_shift=self.det_gem_beta_shift,
                    seg_logits_bn2=seg_for_det,
                    seg_attn_tau=self.det_seg_attn_tau,
                    det_gem_on_seg=self.det_gem_on_seg,
                    det_threshold_centered=self.det_calib_threshold_centered,
                    return_patch_margin=True,
                )
                stage_det_patch_margins.append(det_patch_m)
            else:
                det_logit = dustbin_cleaned_dual_gem_det_logits(
                    vis["det_tokens_raw"][s_idx],
                    main_text[s_idx],
                    stage_sink,
                    w_dust,
                    self.det_logit_scale,
                    self.vpr_gates.gem_raw_p[s_idx],
                    self.vpr_gates.gem_raw_beta[s_idx],
                    grid_side=self.grid_side,
                )
            stage_det_logits.append(det_logit)

        seg_out = self.decoder(
            stage_seg_logits,
            img_size=self.img_size,
            test_mode=test_mode,
            return_probs=not test_mode,
        )
        seg_logits_37_mean = torch.stack([s.float() for s in stage_seg_logits], dim=0).mean(dim=0)
        det_head_logits = torch.stack(stage_det_logits, dim=0).mean(dim=0)  # [B, 2]
        if self.det_tri_evidence and self.det_tri_cls_calib is not None and t0_frozen_b is not None:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                t0_last = t0_frozen_b[:, -1].float()
                t0_bar_cls = F.normalize(t0_last[..., 0] + t0_last[..., 1], dim=-1, eps=1e-6)
                d0_hat = self._normalize_ortho_axis(
                    t0_last[..., 1] - t0_last[..., 0],
                    t0_bar_cls,
                    ortho=True,
                    eps_delta=self.unit_axis_eps_delta,
                )
                cos_cls = torch.einsum("bd,bd->b", vis["cls_token_24"].float(), d0_hat)
                s_cls, b_cls = self.det_tri_cls_calib.scale_and_bias(0)
                m_cls = s_cls * (cos_cls - b_cls)

                m_seg_flat = (seg_logits_37_mean[:, 1] - seg_logits_37_mean[:, 0]).detach().float().flatten(1)
                if sink_mask is not None:
                    eff_s = sink_mask & (~sink_mask.all(dim=-1, keepdim=True))
                    m_seg_flat = m_seg_flat.masked_fill(eff_s, -1e9)
                k_top = max(1, int(round(0.01 * m_seg_flat.shape[1])))
                m_seg_peak = (
                    0.5 * m_seg_flat.max(dim=1).values
                    + 0.5 * torch.topk(m_seg_flat, k=k_top, dim=1).values.mean(dim=1)
                ).clamp(-12.0, 12.0)
                m_head = (det_head_logits[:, 1] - det_head_logits[:, 0]).float()
                w_head, w_cls, w_peak = self.det_tri_weights
                m_tri = w_head * m_head + w_cls * m_cls + w_peak * m_seg_peak
                det_logits = torch.stack([-0.5 * m_tri, 0.5 * m_tri], dim=-1)
        elif self.det_seg_peak_fusion:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                with torch.no_grad():
                    seg_37_det = seg_logits_37_mean.detach().float()
                    smoothed_37 = self.decoder._smooth_tensor(seg_37_det, seg_37_det)
                    m_seg_flat = (smoothed_37[:, 1] - smoothed_37[:, 0]).flatten(1)
                    if sink_mask is not None:
                        eff_s = sink_mask & (~sink_mask.all(dim=-1, keepdim=True))
                        m_seg_flat = m_seg_flat.masked_fill(eff_s, -1e9)
                    k_top = max(1, int(round(0.005 * m_seg_flat.shape[1])))
                    m_seg_peak_raw = (
                        0.70 * m_seg_flat.max(dim=1).values
                        + 0.30 * torch.topk(m_seg_flat, k=k_top, dim=1).values.mean(dim=1)
                    )
                    c_scale = max(float(self.det_seg_peak_scale), 1e-4)
                    m_seg_peak_bounded = c_scale * torch.tanh(
                        (m_seg_peak_raw - float(self.det_seg_peak_center)) / c_scale
                    )
                m_head = (det_head_logits[:, 1] - det_head_logits[:, 0]).float()
                w_p = float(self.det_seg_peak_weight)
                m_fused = (1.0 - w_p) * m_head + w_p * m_seg_peak_bounded
                det_logits = torch.stack([-0.5 * m_fused, 0.5 * m_fused], dim=-1)
        else:
            det_logits = det_head_logits
        det_probs = F.softmax(det_logits.float(), dim=1)

        if not return_aux:
            if test_mode:
                if extra_decoder_modes:
                    extra = {
                        mode: seg_out if mode == self.decoder.decoder_mode else
                        self.decode_seg_logits_with_mode(stage_seg_logits, decoder_mode=mode)
                        for mode in extra_decoder_modes
                    }
                    return seg_out, det_probs[:, 1], extra
                return seg_out, det_probs[:, 1]
            return seg_out, det_logits

        seg_probs_37 = F.softmax(seg_logits_37_mean, dim=1)
        l_kg = torch.zeros((), device=device, dtype=torch.float32)
        l_k = torch.zeros((), device=device, dtype=torch.float32)
        l_text_anchor = torch.zeros((), device=device, dtype=torch.float32)
        if self.text_mode == "internal_lora_softprompt" and self.internal_text is not None and hard_text_u is not None:
            l_kg_it, l_k_it = InternalTextAdapter.compute_hybrid_text_reg(
                hard_text_u,
                soft_text_u,
                self.internal_text.hybrid_alpha_current,
                self.attn_gateway.vision_text_k,
            )
            l_kg = l_kg + l_kg_it
            l_k = l_k + l_k_it
            if self.training and unique_cls is not None:
                t0_frozen_u = torch.stack(
                    [self._get_or_compute_raw_t0(dataset_name, cls, device) for cls in unique_cls],
                    dim=0,
                )
                t0n = t0_frozen_u[..., 0].detach().float()
                t0a = t0_frozen_u[..., 1].detach().float()
                if self.text_anchor_mode == "carrier_diff":
                    tn = main_u[..., 0].float()
                    ta = main_u[..., 1].float()
                    cos_n = F.cosine_similarity(tn, t0n, dim=2)  # [U, G]
                    cos_a = F.cosine_similarity(ta, t0a, dim=2)  # [U, G]
                    if self.text_stage_uniform:
                        sw = torch.ones(self.n_groups, device=cos_n.device, dtype=torch.float32)
                    elif self.n_groups == 3:
                        sw = torch.tensor([0.25, 0.75, 1.0], device=cos_n.device, dtype=torch.float32)
                    elif self.n_groups == 2:
                        sw = torch.tensor([0.75, 1.0], device=cos_n.device, dtype=torch.float32)
                    else:
                        sw = torch.linspace(0.25, 1.0, self.n_groups, device=cos_n.device, dtype=torch.float32)
                    t_bar = F.normalize(tn + ta, dim=2, eps=1e-6)
                    t0_bar = F.normalize(t0n + t0a, dim=2, eps=1e-6)
                    dt = ta - tn
                    dt0 = t0a - t0n
                    dt_u = dt / dt.norm(dim=2, keepdim=True).clamp_min(1e-4)
                    dt0_u = dt0 / dt0.norm(dim=2, keepdim=True).clamp_min(1e-4)
                    l_carrier = 1.0 - (t_bar * t0_bar).sum(dim=2)
                    if self.text_anchor_hinge_diff:
                        l_diff_dir = F.relu(0.80 - (dt_u * dt0_u).sum(dim=2))
                        l_direct = 0.0
                    else:
                        l_diff_dir = 1.0 - (dt_u * dt0_u).sum(dim=2)
                        l_direct = 0.25 * ((1.0 - cos_n) + (1.0 - cos_a)) if self.text_stage_uniform else 0.0
                    l_orth = (dt_u * t0_bar).sum(dim=2).square()
                    m_cone = float(self.text_cone_margin)
                    l_cone = F.relu(m_cone - cos_n) + F.relu(m_cone - cos_a)
                    per_stage = l_carrier + 0.50 * l_diff_dir + 0.25 * l_orth + 1.50 * l_cone + l_direct
                    l_text_anchor = ((per_stage * sw.view(1, -1)).sum(dim=1) / sw.sum()).mean()
                    if float(self.text_gram_weight) > 0.0 and ta.shape[0] >= 2:
                        ta_u = F.normalize(ta, dim=2, eps=1e-6)
                        t0a_u = F.normalize(t0a, dim=2, eps=1e-6)
                        off = ~torch.eye(ta_u.shape[0], dtype=torch.bool, device=ta_u.device)
                        gram_a = torch.einsum("ugd,vgd->guv", ta_u, ta_u)
                        gram_0a = torch.einsum("ugd,vgd->guv", t0a_u, t0a_u)
                        l_gram = ((gram_a - gram_0a).square()[:, off]).mean()
                        l_text_anchor = l_text_anchor + float(self.text_gram_weight) * l_gram
                else:
                    tn = hard_text_u[..., 0].float()
                    ta = hard_text_u[..., 1].float()
                    cos_n = F.cosine_similarity(tn, t0n, dim=2)  # [U, G]
                    cos_a = F.cosine_similarity(ta, t0a, dim=2)  # [U, G]
                    if self.n_groups == 3:
                        sw = torch.tensor([0.0, 0.25, 1.0], device=cos_n.device, dtype=torch.float32)
                    elif self.n_groups == 2:
                        sw = torch.tensor([0.25, 1.0], device=cos_n.device, dtype=torch.float32)
                    else:
                        sw = torch.zeros(self.n_groups, device=cos_n.device, dtype=torch.float32)
                        sw[-1] = 1.0
                        if self.n_groups >= 2:
                            sw[-2] = 0.25
                    l_n = (((1.0 - cos_n) * sw.view(1, -1)).sum(dim=1) / sw.sum()).mean()
                    l_a = (((1.0 - cos_a) * sw.view(1, -1)).sum(dim=1) / sw.sum()).mean()
                    l_text_anchor = l_n + 0.25 * l_a
        elif t0_raw_batch is not None:
            l_kg_ta, l_k_ta = LiteProtoCoPS.compute_dual_space_regularization(
                t0_raw_batch,
                synth_text,
                main_text,
                self.attn_gateway.vision_text_k,
                t0_aligned=t0_batch,
            )
            l_kg = l_kg + l_kg_ta
            l_k = l_k + l_k_ta

        if self.use_protocops and self.lite_protocops is not None and t0_raw_batch is None:
            l_kg_pc, l_k_pc = LiteProtoCoPS.compute_dual_space_regularization(
                t0_batch.detach(),
                synth_text,
                main_text,
                self.attn_gateway.vision_text_k,
            )
            l_kg = l_kg + l_kg_pc
            l_k = l_k + l_k_pc

        return {
            "seg_out": seg_out,
            "seg_probs_37": seg_probs_37,
            "seg_logits_37_mean": seg_logits_37_mean,
            "stage_seg_logits": stage_seg_logits,
            "stage_det_logits": stage_det_logits,
            "det_logits": det_logits,
            "det_head_logits": det_head_logits,
            "stage_det_patch_margins": stage_det_patch_margins,
            "det_probs": det_probs,
            "t0_batch": t0_batch.detach(),
            "l_kg": l_kg,
            "l_k": l_k,
            "l_text_anchor": l_text_anchor,
            "sink_mask": sink_mask,
            "stage_sink_masks": vis["stage_sink_masks"],
            "proto_sink_mask": vis["proto_sink_mask"],
            "sink_indices": vis["sink_indices"],
            "pruning_meta": vis["pruning_meta"],
            "seg_tokens": vis["seg_tokens"],
            "det_tokens_raw": vis["det_tokens_raw"],
        }
