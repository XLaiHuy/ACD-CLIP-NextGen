"""Module Group D (M4): Curriculum Keep-Ratio, Zero-Origin Family-Safe Anchoring, Frobenius Ball & 4-View TTA Distillation."""

from __future__ import annotations

import math
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import DEFAULT_KEEP_RATIOS

ANCHOR_GRAD_EPS = 1.0e-12
ANCHOR_TASK_FLOOR_MULTIPLIER = 1.0e-6
ANCHOR_TASK_FLOOR_MIN = 1.0e-12
ANCHOR_FAMILY_BUDGET_DEFAULT = 0.10

ZERO_ORIGIN_FAMILY_NAMES = (
    "dw_rep_conv_lora",
    "lora_a_visual",
    "m_i_w",
    "seg_lowrank_head",
    "det_lowrank_head",
    "seg_stage_ln",
    "det_stage_ln",
    "seg_layer_norms",
    "det_layer_norms",
    "seg_logit_calib",
    "det_logit_calib",
    "internal_text",
    "stage_text_align",
    "query_subspace_dcs",
    "direction_logits",
    "compact_qk",
    "lite_protocops",
    "scale_decoder_gate",
    "vpr_gates",
    "remaining_adapter_params",
)


def get_curriculum_keep_ratios(
    epoch_one_based: int,
    target_ratios: tuple[float, float] = DEFAULT_KEEP_RATIOS,
) -> tuple[float, float]:
    """Curriculum keep ratios: dense warmup epochs 1-2, midpoint epoch 3, target sparse 4+."""
    ep = int(epoch_one_based)
    r1, r2 = float(target_ratios[0]), float(target_ratios[1])
    if ep <= 2:
        return (1.0, 1.0)
    if ep == 3:
        return (0.5 * (1.0 + r1), 0.5 * (1.0 + r2))
    return (r1, r2)


def get_dfg_beta_for_epoch(
    epoch_one_based: int,
    beta_max: float = 0.10,
) -> float:
    """Warmup010 schedule for QuerySubspaceDCS residual gate: 0.0 (E1-3) -> 0.5*beta (E4-6) -> beta (E7+)."""
    ep = int(epoch_one_based)
    b_max = float(beta_max)
    if ep <= 3:
        return 0.0
    if ep <= 6:
        return 0.5 * b_max
    return b_max


def patch_multi_similarity_hard_mining_loss(
    seg_probs: torch.Tensor,
    mask: torch.Tensor,
    *,
    grid_side: int = 37,
    margin: float = 0.10,
    alpha: float = 2.0,
    beta: float = 40.0,
    base: float = 0.50,
    topk_bg_fraction: float = 0.05,
    bg_floor_norm: float = 0.08,
    bg_floor_anom: float = 0.15,
) -> torch.Tensor:
    """Boundary-buffered 37x37 Hard-Mining + Non-Saturating Top-5% Background Suppression Loss (FP32).

    Fixes asymmetric avg_pool/max_pool boundary poisoning by requiring core_pos >= 0.25 positive
    fraction (with fallback to any_pos only for sub-patch micro-defects) while excluding partial
    boundary cells and their 3x3 dilation ring from valid negatives, and applies non-saturating
    -log(1 - p) top-k background suppression down to bg_floor on normal/background patches.
    """
    scores_map = seg_probs[:, 1:2].float()
    mask_map = (mask[:, 0:1].float() > 0.5).float()
    g_side = int(grid_side)
    if scores_map.shape[-2] > g_side or scores_map.shape[-1] > g_side:
        scores_grid = F.adaptive_avg_pool2d(scores_map, (g_side, g_side))
    else:
        scores_grid = scores_map

    target_hw = (int(scores_grid.shape[-2]), int(scores_grid.shape[-1]))
    if mask_map.shape[-2:] != target_hw:
        frac_pos = F.adaptive_avg_pool2d(mask_map, target_hw)
        any_pos = F.adaptive_max_pool2d(mask_map, target_hw) > 0.5
        core_pos = frac_pos >= 0.25
        # Preserve sub-patch tiny defects when no 37x37 block reaches 25% area
        no_core = any_pos.any(dim=(-2, -1), keepdim=True) & (~core_pos.any(dim=(-2, -1), keepdim=True))
        pos_grid = torch.where(no_core, any_pos, core_pos)
    else:
        any_pos = mask_map > 0.5
        pos_grid = any_pos

    dilated_pos = F.max_pool2d(any_pos.float(), kernel_size=3, stride=1, padding=1) > 0.5
    valid_neg_grid = ~dilated_pos

    zero = scores_grid.sum() * 0.0
    zero_const = scores_grid.new_zeros((), dtype=torch.float32)
    a = float(alpha)
    b = float(beta)
    lam = float(base)
    m = float(margin)
    floor_n = float(bg_floor_norm)
    floor_a = float(bg_floor_anom)
    log1m_fn = math.log(1.0 - floor_n)
    log1m_fa = math.log(1.0 - floor_a)
    losses: list[torch.Tensor] = []

    def _bg_floor_penalty(neg_sc: torch.Tensor, floor_val: float, log1m_floor: float) -> torch.Tensor:
        if neg_sc.numel() == 0:
            return zero
        k_top = max(1, min(int(round(float(topk_bg_fraction) * neg_sc.numel())), neg_sc.numel()))
        top_neg = torch.topk(neg_sc, k=k_top, dim=0).values
        active = top_neg[top_neg > floor_val]
        if active.numel() == 0:
            return zero
        act_safe = active.clamp(max=1.0 - 1e-6)
        return (-torch.log(1.0 - act_safe) + log1m_floor + (active - floor_val)).mean()

    for sc, pos_m, neg_m in zip(scores_grid[:, 0], pos_grid[:, 0], valid_neg_grid[:, 0]):
        pos_scores = sc[pos_m]
        neg_scores = sc[neg_m]
        if neg_scores.numel() == 0:
            losses.append(zero)
            continue
        if pos_scores.numel() == 0:
            losses.append(_bg_floor_penalty(neg_scores, floor_n, log1m_fn))
            continue

        neg_thr = pos_scores.min().detach() - m
        pos_thr = neg_scores.max().detach() + m
        hard_neg = neg_scores[neg_scores > neg_thr]
        hard_pos = pos_scores[pos_scores < pos_thr]

        l_neg = (
            torch.logaddexp(zero_const, torch.logsumexp(b * (hard_neg - lam), dim=0)) / b
            if hard_neg.numel() > 0
            else zero
        )
        l_pos = (
            torch.logaddexp(zero_const, torch.logsumexp(-a * (hard_pos - lam), dim=0)) / a
            if hard_pos.numel() > 0
            else zero
        )
        l_bg = _bg_floor_penalty(neg_scores, floor_a, log1m_fa)
        losses.append(l_pos + l_neg + 0.5 * l_bg)

    return torch.stack(losses).mean()


def inter_image_peak_ranking_loss(
    seg_probs: torch.Tensor,
    masks: torch.Tensor,
    labels: torch.Tensor,
    *,
    margin: float = 0.35,
    bg_floor: float = 0.01,
) -> torch.Tensor:
    """Batch-level normal peak suppression + cross-image foreground peak ranking (domain-tag-free FP32).

    Directly drives normal-image anomaly map peaks (pmN_med) below bg_floor and maintains a
    clean global probability separation between normal peaks and anomalous foreground peaks in mixed mini-batches.
    """
    p_anom_2d = seg_probs[:, 1].float()  # [B, H, W]
    m_2d = masks.unsqueeze(1) if masks.ndim == 3 else masks[:, 0:1]
    if m_2d.shape[-2:] != p_anom_2d.shape[-2:]:
        fg = F.interpolate(m_2d.float(), size=p_anom_2d.shape[-2:], mode="nearest").squeeze(1) > 0.5
    else:
        fg = m_2d.squeeze(1).float() > 0.5

    p_anom = p_anom_2d.flatten(1)  # [B, HW]
    fg_flat = fg.flatten(1)  # [B, HW]
    pmax = p_anom.amax(dim=1)
    k_top = max(1, p_anom.shape[1] // 1000)
    ptop = p_anom.topk(k=k_top, dim=1).values.mean(dim=1)
    peak = 0.5 * pmax + 0.5 * ptop
    fg_pmax = p_anom.masked_fill(~fg_flat, -1.0).amax(dim=1)

    mask_sum = fg_flat.sum(dim=1)
    lbl = labels.long()
    is_norm = (lbl == 0) & (mask_sum == 0)
    is_anom = mask_sum >= 1

    loss = p_anom.sum() * 0.0
    if bool(is_norm.any()):
        bf = float(bg_floor)
        l_norm = (
            F.relu(pmax[is_norm] - bf).square().mean()
            + F.relu(peak[is_norm] - bf).square().mean()
        )
        loss = loss + l_norm
    if bool(is_norm.any()) and bool(is_anom.any()):
        diff = pmax[is_norm].unsqueeze(1) - fg_pmax[is_anom].unsqueeze(0) + float(margin)
        loss = loss + F.relu(diff).mean()
    return loss


def hpa_dsr_v7_loss(
    seg_probs: torch.Tensor,
    mask: torch.Tensor,
    *,
    topk_fraction: float = 0.05,
    pmax_weight: float = 0.25,
    anom_margin: float = 0.05,
    bg_floor: float = 0.02,
    far_bg_floor: float = 0.05,
) -> torch.Tensor:
    """Full-resolution 518x518 non-saturating log-barrier HPA-DSR loss with floor (FP32).

    - Normal images (mask.sum() == 0): applies non-vanishing -log(1 - p) barrier on hard BG > bg_floor.
    - Anomalous images: enforces hard BG <= mean(top-5% FG) - anom_margin plus far-BG log-barrier outside 3x3 FG.
    """
    p_anom = seg_probs[:, 1].float()  # [B, H, W]
    if mask.shape[-2:] != p_anom.shape[-2:]:
        fg = F.interpolate(mask[:, 0:1].float(), size=p_anom.shape[-2:], mode="nearest").squeeze(1) > 0.5
    else:
        fg = mask[:, 0].float() > 0.5

    dilated_fg = F.max_pool2d(fg.float().unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1) > 0.5
    zero = p_anom.sum() * 0.0
    losses: list[torch.Tensor] = []
    frac = float(topk_fraction)
    pw = float(pmax_weight)
    m = float(anom_margin)
    bf = float(bg_floor)
    fbf = float(far_bg_floor)
    log1m_bf = math.log(1.0 - bf)
    log1m_fbf = math.log(1.0 - fbf)

    for b in range(p_anom.shape[0]):
        pm = p_anom[b]
        fg_b = fg[b]
        fg_scores = pm[fg_b]
        bg_scores = pm[~fg_b]
        if bg_scores.numel() == 0:
            losses.append(zero)
            continue
        k_bg = max(1, min(int(round(frac * bg_scores.numel())), bg_scores.numel()))
        hard_bg = torch.topk(bg_scores, k=k_bg, dim=0).values
        if fg_scores.numel() == 0:
            active_bg = hard_bg[hard_bg > bf]
            if active_bg.numel() > 0:
                l_hb = (-torch.log(1.0 - active_bg.clamp(max=1.0 - 1e-6)) + log1m_bf).mean()
            else:
                l_hb = zero
            p_max = bg_scores.max()
            if float(p_max.item()) > bf:
                l_mx = -torch.log(1.0 - p_max.clamp(max=1.0 - 1e-6)) + log1m_bf
            else:
                l_mx = zero
            losses.append(l_hb + pw * l_mx)
        else:
            k_fg = max(1, min(int(round(frac * fg_scores.numel())), fg_scores.numel()))
            hard_fg = torch.topk(fg_scores, k=k_fg, dim=0).values
            far_bg = pm[~dilated_fg[b]]
            rank_bg = far_bg if far_bg.numel() > 0 else bg_scores
            k_rbg = max(1, min(int(round(frac * rank_bg.numel())), rank_bg.numel()))
            hard_bg = torch.topk(rank_bg, k=k_rbg, dim=0).values
            l_rank = F.relu(hard_bg - hard_fg.mean() + m).mean()
            l_far = zero
            if far_bg.numel() > 0:
                k_far = max(1, min(int(round(frac * far_bg.numel())), far_bg.numel()))
                hard_far = torch.topk(far_bg, k=k_far, dim=0).values
                act_far = hard_far[hard_far > fbf]
                if act_far.numel() > 0:
                    l_far = (-torch.log(1.0 - act_far.clamp(max=1.0 - 1e-6)) + log1m_fbf).mean()
            losses.append(l_rank + 0.25 * l_far)

    return torch.stack(losses).mean()


def region_balanced_logit_bce_37(
    seg_logits_37: torch.Tensor,
    mask: torch.Tensor,
    *,
    fg_weight: float = 0.5,
    use_any_fg: bool = False,
) -> torch.Tensor:
    """Region-balanced binary logit BCE on 37x37 grid with configurable FG weight and core/any FG selection (FP32)."""
    m = (seg_logits_37[:, 1] - seg_logits_37[:, 0]).float()  # [B, H, W]
    hw = m.shape[-2:]
    mask_f = mask[:, 0:1].float()
    any_fg = F.adaptive_max_pool2d(mask_f, hw).squeeze(1) > 0.5
    if use_any_fg:
        fg = any_fg
    else:
        core_fg = F.adaptive_avg_pool2d(mask_f, hw).squeeze(1) >= 0.25
        has_core = core_fg.flatten(1).any(dim=1).view(-1, 1, 1)
        fg = torch.where(has_core, core_fg, any_fg)
    bg = ~fg
    zero = m.sum() * 0.0
    l_fg = F.softplus(-m[fg]).mean() if bool(fg.any()) else zero
    l_bg = F.softplus(m[bg]).mean() if bool(bg.any()) else zero
    w_fg = float(fg_weight)
    return w_fg * l_fg + (1.0 - w_fg) * l_bg


def logit_calibrated_normal_peak_loss(
    seg_logits_37: torch.Tensor,
    mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    norm_cap: float = -3.0,
    margin_cap: float = 4.5,
    inter_margin: float = 3.0,
    cap_weight: float = 0.03,
    norm_weight: float = 0.15,
    inter_weight: float = 0.08,
    zero_offset_peak: bool = False,
    intra_auc_weight: float = 0.0,
    pos_margin_cap: float | None = None,
    neg_margin_cap: float | None = None,
    bg_pos_weight: float = 0.0,
) -> torch.Tensor:
    """Non-saturating logit-space normal-peak cap, asymmetric margin cap, BG suppression & ranking (FP32)."""
    m_37 = (seg_logits_37[:, 1] - seg_logits_37[:, 0]).float()  # [B, H, W]
    zero = m_37.sum() * 0.0
    if pos_margin_cap is not None or neg_margin_cap is not None:
        pos_c = float(margin_cap if pos_margin_cap is None else pos_margin_cap)
        neg_c = float(margin_cap if neg_margin_cap is None else neg_margin_cap)
        l_mcap = 0.5 * F.relu(m_37 - pos_c).square().mean() + 0.5 * F.relu(-m_37 - neg_c).square().mean()
    else:
        l_mcap = F.relu(m_37.abs() - float(margin_cap)).square().mean()

    lbl = labels.long()
    is_norm = lbl == 0
    is_anom = lbl == 1
    l_norm = zero
    if bool(is_norm.any()):
        flat_n = m_37[is_norm].flatten(1)
        k_top = max(1, int(round(0.01 * flat_n.shape[1])))
        top_mean = torch.topk(flat_n, k=k_top, dim=1).values.mean(dim=1)
        if zero_offset_peak:
            peak = 0.5 * flat_n.max(dim=1).values + 0.5 * top_mean
            l_norm = F.relu(peak - float(norm_cap)).square().mean()
        else:
            lse_peak = 0.25 * torch.logsumexp(4.0 * flat_n, dim=1)
            l_norm = (
                F.relu(lse_peak - float(norm_cap)).square().mean()
                + F.relu(top_mean - float(norm_cap)).square().mean()
            )

    l_inter = zero
    fg_37 = None
    if bool(is_anom.any()) and (bool(is_norm.any()) or float(intra_auc_weight) > 0.0):
        fg_37 = (
            F.adaptive_max_pool2d(mask[is_anom, 0:1].float(), m_37.shape[-2:]).squeeze(1) > 0.5
        )
    if bool(is_norm.any()) and bool(is_anom.any()) and fg_37 is not None:
        max_n = m_37[is_norm].flatten(1).max(dim=1).values  # [Bn]
        m_anom = m_37[is_anom]
        fg_tops: list[torch.Tensor] = []
        for idx in range(m_anom.shape[0]):
            vals = m_anom[idx][fg_37[idx]]
            if vals.numel() > 0:
                if zero_offset_peak:
                    k_fg = max(1, int(round(0.25 * vals.numel())))
                    fg_tops.append(0.5 * vals.mean() + 0.5 * torch.topk(vals, k=k_fg, dim=0).values.mean())
                else:
                    k_fg = max(1, int(round(0.10 * vals.numel())))
                    fg_tops.append(torch.topk(vals, k=k_fg, dim=0).values.mean())
        if fg_tops:
            fg_t = torch.stack(fg_tops, dim=0)  # [Ba]
            l_inter = F.relu(max_n.unsqueeze(1) - fg_t.unsqueeze(0) + float(inter_margin)).mean()

    l_auc = zero
    if float(intra_auc_weight) > 0.0 and bool(is_anom.any()) and fg_37 is not None:
        m_anom = m_37[is_anom]
        dilated_fg = F.max_pool2d(fg_37.float().unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1) > 0.5
        auc_terms: list[torch.Tensor] = []
        for idx in range(m_anom.shape[0]):
            fg_v = m_anom[idx][fg_37[idx]]
            far_bg = m_anom[idx][~dilated_fg[idx]]
            if far_bg.numel() == 0:
                far_bg = m_anom[idx][~fg_37[idx]]
            if fg_v.numel() > 0 and far_bg.numel() > 0:
                k_hbg = max(1, int(round(0.10 * far_bg.numel())))
                hard_bg = torch.topk(far_bg, k=k_hbg, dim=0).values.mean()
                bulk_bg = far_bg.mean()
                fg_m = fg_v.mean()
                auc_terms.append(
                    0.5 * F.softplus(hard_bg - fg_m + 1.5)
                    + 0.5 * F.softplus(bulk_bg - fg_m + 2.5)
                )
        if auc_terms:
            l_auc = torch.stack(auc_terms, dim=0).mean()

    l_bg_pos = zero
    if float(bg_pos_weight) > 0.0:
        is_fg_any = F.adaptive_max_pool2d(mask[:, 0:1].float(), m_37.shape[-2:]).squeeze(1) > 0.5
        dilated_any = F.max_pool2d(is_fg_any.float().unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1) > 0.5
        far_bg_all = ~dilated_any
        if bool(far_bg_all.any()):
            l_bg_pos = F.relu(m_37[far_bg_all] + 0.5).square().mean()

    return (
        float(cap_weight) * l_mcap
        + float(norm_weight) * l_norm
        + float(inter_weight) * l_inter
        + float(intra_auc_weight) * l_auc
        + float(bg_pos_weight) * l_bg_pos
    )


def det_stage_margin_cap_loss(
    stage_det_logits: list[torch.Tensor],
    *,
    margin_cap: float = 5.0,
) -> torch.Tensor:
    """Soft quadratic cap preventing per-stage det margin saturation (FP32)."""
    if not stage_det_logits:
        return torch.zeros(())
    caps = [
        F.relu((d[:, 1] - d[:, 0]).float().abs() - float(margin_cap)).square().mean()
        for d in stage_det_logits
    ]
    return torch.stack(caps, dim=0).mean()


def det_patch_spatial_contrast_loss(
    stage_patch_margins: list[torch.Tensor],
    mask: torch.Tensor,
    labels: torch.Tensor,
    sink_masks: list[torch.Tensor] | None = None,
    *,
    grid_side: int = 37,
    norm_cap: float = 0.0,
    topk_frac: float = 0.05,
    fg_margin: float = 0.12,
) -> torch.Tensor:
    """Supervise det_proj patch margins spatially (FG vs far-BG + normal peak cap) to stop BG memorization."""
    if not stage_patch_margins:
        return torch.zeros((), device=mask.device, dtype=torch.float32)
    zero = stage_patch_margins[0].sum().float() * 0.0
    lbl = labels.long()
    is_norm = lbl == 0
    is_anom = lbl == 1
    losses: list[torch.Tensor] = []
    for idx, raw_m in enumerate(stage_patch_margins):
        m_s = raw_m.float()
        bsz, n_tok = m_s.shape
        if sink_masks is not None and idx < len(sink_masks):
            sm = sink_masks[idx]
            eff_sink = sm & (~sm.all(dim=-1, keepdim=True))
        else:
            eff_sink = torch.zeros((bsz, n_tok), dtype=torch.bool, device=m_s.device)

        l_s = zero
        if bool(is_norm.any()):
            m_n = m_s[is_norm].masked_fill(eff_sink[is_norm], -1.0)
            k_n = max(1, int(round(float(topk_frac) * float(n_tok))))
            top_n = torch.topk(m_n, k=k_n, dim=1).values.mean(dim=1)
            l_s = l_s + F.relu(top_n - float(norm_cap)).square().mean()

        if bool(is_anom.any()) and int(grid_side) * int(grid_side) == n_tok:
            fg_2d = F.adaptive_max_pool2d(mask[is_anom, 0:1].float(), (int(grid_side), int(grid_side))).squeeze(1) > 0.5
            dil_2d = F.max_pool2d(fg_2d.float().unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1) > 0.5
            fg_f = fg_2d.flatten(1) & (~eff_sink[is_anom])
            far_bg_f = (~dil_2d.flatten(1)) & (~eff_sink[is_anom])
            m_a = m_s[is_anom]
            stage_anom_terms: list[torch.Tensor] = []
            for b in range(m_a.shape[0]):
                fg_vals = m_a[b][fg_f[b]]
                bg_vals = m_a[b][far_bg_f[b]]
                if fg_vals.numel() > 0 and bg_vals.numel() > 0:
                    k_fg = max(1, int(round(0.25 * float(fg_vals.numel()))))
                    k_bg = max(1, int(round(float(topk_frac) * float(bg_vals.numel()))))
                    fg_top = torch.topk(fg_vals, k=k_fg, dim=0).values.mean()
                    bg_top = torch.topk(bg_vals, k=k_bg, dim=0).values.mean()
                    bg_bulk_cap = F.relu(bg_vals.mean() - float(norm_cap)).square()
                    stage_anom_terms.append(
                        F.softplus(4.0 * (bg_top - fg_top + float(fg_margin))) + 0.5 * bg_bulk_cap
                    )
            if stage_anom_terms:
                l_s = l_s + torch.stack(stage_anom_terms, dim=0).mean()
        losses.append(l_s)
    return torch.stack(losses, dim=0).mean()


def get_protocops_alpha_for_epoch(
    epoch_one_based: int,
    alpha_max: float = 0.20,
    freeze_epochs: int = 3,
) -> float:
    """Staged HPA-DSR schedule matching ACD-CLIP++ (0.0 -> 0.05 -> 0.10 -> 0.20)."""
    ep = int(epoch_one_based)
    if ep <= freeze_epochs:
        return 0.0
    warm = ep - freeze_epochs
    if warm == 1:
        return 0.25 * float(alpha_max)
    if warm == 2:
        return 0.50 * float(alpha_max)
    return float(alpha_max)


def zero_origin_parameter_family(name: str) -> str:
    """Partition every trainable adapter parameter into exactly one semantic family."""
    if name.startswith(("dw_adapters.", "task_heads.seg_proj.", "task_heads.det_proj.")) and name.endswith(
        (".lora_A", ".lora_A_lin", ".lora_A_nl")
    ):
        return "lora_a_visual"
    if name.startswith("dw_adapters."):
        return "dw_rep_conv_lora"
    if name.startswith("m_i_w."):
        return "m_i_w"
    if name.startswith("task_heads.seg_proj.") and ".stage_ln." in name:
        return "seg_stage_ln"
    if name.startswith("task_heads.det_proj.") and ".stage_ln." in name:
        return "det_stage_ln"
    if name.startswith("task_heads.seg_proj."):
        return "seg_lowrank_head"
    if name.startswith("task_heads.det_proj."):
        return "det_lowrank_head"
    if name.startswith("task_heads.seg_layer_norms."):
        return "seg_layer_norms"
    if name.startswith("task_heads.det_layer_norms."):
        return "det_layer_norms"
    if name == "seg_prior_bias" or name.startswith("seg_logit_calib."):
        return "seg_logit_calib"
    if name.startswith(("det_logit_calib.", "det_tri_cls_calib.")):
        return "det_logit_calib"
    if name.startswith("text_aligner."):
        return "stage_text_align"
    if name.startswith("internal_text."):
        return "internal_text"
    if name.startswith("attn_gateway.dcs_branches.") or name == "attn_gateway.dcs_raw_gamma":
        if name.endswith(".direction_logits"):
            return "direction_logits"
        return "query_subspace_dcs"
    if name.startswith("attn_gateway.vision_text_q.") or name.startswith("attn_gateway.vision_text_k."):
        return "compact_qk"
    if name.startswith("lite_protocops."):
        return "lite_protocops"
    if name.startswith("decoder."):
        return "scale_decoder_gate"
    if name.startswith("vpr_gates."):
        return "vpr_gates"
    return "remaining_adapter_params"


def classify_anchor_origin_policy(name: str) -> str:
    """Return 'zero', 'init', 'unanchored', or 'generic_init' for clean parameter-family anchoring.

    Random Kaiming/Xavier input projections (lora_A_*, conv_3x3/5x5, compact Q/K, DCS projections,
    lite_protocops latent projections) are NOT anchored to Step-0 random noise; output residuals
    (lora_B*, bias_A_nl, out_proj, direction_logits, dcs_raw_gamma, gate_bias, conf_bias, vpr_gates)
    anchor toward literal 0.0, while CLIP-preserving structural weights (stage_ln, m_i_w, id_scale,
    LayerNorm weights, gate_raw_scale, conf_raw_scale) anchor toward Step-0 init.
    """
    fam = zero_origin_parameter_family(name)
    if fam in ("internal_text", "vpr_gates", "scale_decoder_gate", "seg_logit_calib", "det_logit_calib", "lora_a_visual", "direction_logits"):
        return "unanchored"
    if name == "attn_gateway.dcs_raw_gamma" or name.endswith(".nl_raw_gate"):
        return "unanchored"
    if fam == "remaining_adapter_params":
        return "generic_init"
    if (
        name.endswith(".lora_B")
        or name.endswith(".lora_B_lin")
        or name.endswith(".lora_B_nl")
        or name.endswith(".bias_A_nl")
        or name.startswith("text_aligner.lora_Bs.")
        or name == "lite_protocops.out_proj.weight"
    ):
        return "zero"
    if ".stage_ln." in name or name.endswith(".base_gate") or name.endswith(".gamma_w0"):
        return "init"
    if ".lat_ln." in name:
        return "unanchored"
    if fam in ("m_i_w", "seg_layer_norms", "det_layer_norms", "seg_stage_ln", "det_stage_ln") or name.startswith("text_aligner.lns."):
        return "zero" if name.endswith(".bias") else "init"
    if name.endswith(".id_scale"):
        return "init"
    return "unanchored"


class ZeroOriginFamilySafeAnchor:
    """Family-Safe Anchor with semantic origin separation, analytic raw grads & Frobenius ball projection."""

    def __init__(
        self,
        adapter_module: nn.Module,
        *,
        rho: float = ANCHOR_FAMILY_BUDGET_DEFAULT,
    ):
        self.rho = float(rho)
        self.origin_epoch: int = 0
        self.origin: dict[str, torch.Tensor] = {}
        self.origin_kinds: dict[str, str] = {}
        self.family_ref_norm_sq: dict[str, float] = {}
        self.families: dict[str, list[tuple[str, nn.Parameter]]] = {f: [] for f in ZERO_ORIGIN_FAMILY_NAMES}

        allow = (
            set(adapter_module.adapter_parameter_names())
            if hasattr(adapter_module, "adapter_parameter_names")
            else None
        )
        for name, param in sorted(adapter_module.named_parameters(), key=lambda item: item[0]):
            if allow is not None:
                if name not in allow:
                    continue
            elif name.startswith("clipmodel.") or name.startswith("image_encoder.") or (not param.requires_grad):
                continue
            fam = zero_origin_parameter_family(name)
            self.families[fam].append((name, param))
            kind = classify_anchor_origin_policy(name)
            self.origin_kinds[name] = kind
            if kind == "zero":
                self.origin[name] = torch.zeros_like(param.detach(), dtype=torch.float32)
            elif kind in ("init", "generic_init"):
                self.origin[name] = param.detach().float().clone()
        self._recompute_family_ref_norms()

    def _recompute_family_ref_norms(self) -> None:
        self.family_ref_norm_sq = {}
        for fam, entries in self.families.items():
            sq = 0.0
            for name, _ in entries:
                if name in self.origin:
                    sq += float(self.origin[name].detach().float().square().sum().item())
            # Scale by 100.0 baseline so low-norm residual heads (lora_B~0 -> ref_sq~1) are NOT over-penalized
            # while high-norm structural norms (stage_ln ~ 5500) normalize proportionally.
            self.family_ref_norm_sq[fam] = max(sq / 100.0, 1.0)

    def snapshot_current_as_origin(
        self,
        adapter_module: nn.Module,
        *,
        anchor_all_visual: bool = True,
        epoch: int = 1,
        anchor_lora_a: bool = False,
        anchor_text_and_qk: bool = False,
        keep_lora_b_zero_origin: bool = False,
        anchor_calib: bool = False,
    ) -> None:
        """Anchor converged weights to Epoch-k while respecting zero-origin/calib & bounded-gate policies."""
        self.origin.clear()
        self.origin_kinds.clear()
        self.families = {f: [] for f in ZERO_ORIGIN_FAMILY_NAMES}
        non_visual_fams = {
            "stage_text_align",
            "lite_protocops",
            "vpr_gates",
            "scale_decoder_gate",
            "seg_logit_calib",
            "det_logit_calib",
            "direction_logits",
        }
        if anchor_calib:
            non_visual_fams.discard("seg_logit_calib")
            non_visual_fams.discard("det_logit_calib")
        if not anchor_text_and_qk:
            non_visual_fams.update({"internal_text", "compact_qk"})
        if int(epoch) <= 3:
            # dfg_beta == 0.0 during E1-E3: DCS branches are still untrained Step-0 random noise
            non_visual_fams.update({"query_subspace_dcs"})
        allow = (
            set(adapter_module.adapter_parameter_names())
            if hasattr(adapter_module, "adapter_parameter_names")
            else None
        )
        for name, param in sorted(adapter_module.named_parameters(), key=lambda item: item[0]):
            if allow is not None:
                if name not in allow:
                    continue
            elif name.startswith("clipmodel.") or name.startswith("image_encoder.") or (not param.requires_grad):
                continue
            fam = zero_origin_parameter_family(name)
            self.families[fam].append((name, param))
            is_random_lora_in = (not anchor_lora_a) and name.endswith((".lora_A", ".lora_A_lin", ".lora_A_nl"))
            is_soft_prompt = name.startswith("internal_text.soft_prompt.")
            is_bounded_gate = name.endswith(".nl_raw_gate") or name == "attn_gateway.dcs_raw_gamma"
            is_zero_origin_head = bool(keep_lora_b_zero_origin) and (classify_anchor_origin_policy(name) == "zero")
            if (
                anchor_all_visual
                and fam not in non_visual_fams
                and not is_random_lora_in
                and not is_soft_prompt
                and not is_bounded_gate
                and not is_zero_origin_head
            ):
                self.origin_kinds[name] = f"epoch{int(epoch)}"
                self.origin[name] = param.detach().float().clone()
            else:
                kind = classify_anchor_origin_policy(name)
                self.origin_kinds[name] = kind
                if kind == "zero":
                    self.origin[name] = torch.zeros_like(param.detach(), dtype=torch.float32)
                elif kind in ("init", "generic_init"):
                    self.origin[name] = param.detach().float().clone()
        self.origin_epoch = int(epoch)
        self._recompute_family_ref_norms()

    def state_dict(self) -> dict:
        return {
            "rho": self.rho,
            "origin_epoch": int(self.origin_epoch),
            "origin": {k: v.detach().cpu().clone() for k, v in self.origin.items()},
            "origin_kinds": dict(self.origin_kinds),
            "family_ref_norm_sq": dict(self.family_ref_norm_sq),
        }

    def load_state_dict(self, state: Mapping) -> None:
        self.rho = float(state.get("rho", self.rho))
        self.origin_epoch = int(state.get("origin_epoch", 0))
        if "origin" in state:
            self.origin = {k: v.detach().float().clone() for k, v in state["origin"].items()}
        if "origin_kinds" in state:
            self.origin_kinds = dict(state["origin_kinds"])
        if "family_ref_norm_sq" in state:
            self.family_ref_norm_sq = {str(k): max(float(v), 1.0) for k, v in state["family_ref_norm_sq"].items()}
        else:
            self._recompute_family_ref_norms()

    def compute_raw_anchor_gradients(self, adapter_module: nn.Module) -> dict[str, torch.Tensor | None]:
        """Analytic FP32 normalized anchor gradients (param - origin) / max(||ref_fam||^2 / 100.0, 1.0)."""
        raw: dict[str, torch.Tensor | None] = {}
        for name, param in adapter_module.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.origin:
                raw[name] = None
            else:
                fam = zero_origin_parameter_family(name)
                denom = max(self.family_ref_norm_sq.get(fam, 1.0), 1.0)
                ref = self.origin[name].to(device=param.device, dtype=torch.float32)
                raw[name] = (param.detach().float() - ref) / denom
        return raw

    def loss(self, adapter_module: nn.Module) -> torch.Tensor:
        device = next(adapter_module.parameters()).device
        total_norm_sq = torch.zeros((), device=device, dtype=torch.float32)
        for name, param in adapter_module.named_parameters():
            if name not in self.origin or not param.requires_grad:
                continue
            fam = zero_origin_parameter_family(name)
            denom = max(self.family_ref_norm_sq.get(fam, 1.0), 1.0)
            ref = self.origin[name].to(device=param.device, dtype=torch.float32)
            total_norm_sq = total_norm_sq + (param.float() - ref).square().sum() / denom
        return 0.5 * total_norm_sq

    def family_distances(self, adapter_module: nn.Module) -> dict[str, float]:
        param_map = dict(adapter_module.named_parameters())
        dists: dict[str, float] = {}
        for fam, entries in self.families.items():
            sq = None
            for name, _ in entries:
                p = param_map.get(name)
                if p is None or name not in self.origin:
                    continue
                term = (p.detach().float() - self.origin[name].to(device=p.device, dtype=torch.float32)).square().sum()
                sq = term if sq is None else (sq + term)
            dists[fam] = 0.0 if sq is None else float(sq.sqrt().item())
        return dists

    @torch.no_grad()
    def project_family_ball(
        self,
        adapter_module: nn.Module,
        max_radii: float | Mapping[str, float],
    ) -> dict[str, float]:
        """Project anchored parameters back inside family Frobenius ball ||theta_f - origin_f||_F <= R_f."""
        param_map = dict(adapter_module.named_parameters())
        post_dists: dict[str, float] = {}
        for fam, entries in self.families.items():
            if not entries:
                continue
            radius = float(max_radii[fam]) if isinstance(max_radii, Mapping) and fam in max_radii else (
                None if isinstance(max_radii, Mapping) else float(max_radii)
            )
            sq = None
            anchored_entries: list[tuple[str, nn.Parameter]] = []
            for name, _ in entries:
                p = param_map.get(name)
                if p is None or name not in self.origin:
                    continue
                anchored_entries.append((name, p))
                term = (p.detach().float() - self.origin[name].to(device=p.device, dtype=torch.float32)).square().sum()
                sq = term if sq is None else (sq + term)
            if sq is None:
                post_dists[fam] = 0.0
                continue
            dist = float(sq.sqrt().item())
            if radius is not None and radius >= 0.0 and dist > radius and dist > 0.0:
                scale = radius / dist
                for name, p in anchored_entries:
                    ref = self.origin[name].to(device=p.device, dtype=torch.float32)
                    proj = ref + (p.detach().float() - ref) * scale
                    p.copy_(proj.to(dtype=p.dtype))
                post_dists[fam] = radius
            else:
                post_dists[fam] = dist
        return post_dists

    def apply_family_budget(
        self,
        adapter_module: nn.Module,
        *,
        task_gradients: Mapping[str, torch.Tensor | None],
        raw_anchor_gradients: Mapping[str, torch.Tensor | None] | None = None,
        anchor_lambda: float = 0.002,
    ) -> dict:
        """Replace parameter grads with task + family-capped anchor grads (ratio <= rho without sibling starvation)."""
        if raw_anchor_gradients is None:
            raw_anchor_gradients = self.compute_raw_anchor_gradients(adapter_module)

        device = next(adapter_module.parameters()).device
        total_params = max(sum(p.numel() for n, p in adapter_module.named_parameters()
                               if p.requires_grad and not n.startswith("private.")), 1)
        task_sq_total = torch.zeros((), device=device, dtype=torch.float32)
        for name, param in adapter_module.named_parameters():
            if not param.requires_grad:
                continue
            g = task_gradients.get(name)
            if g is not None:
                task_sq_total = task_sq_total + g.detach().float().square().sum().to(device=device)
        global_task_norm = float(task_sq_total.sqrt().item())
        task_floor = max(ANCHOR_TASK_FLOOR_MIN, ANCHOR_TASK_FLOOR_MULTIPLIER * global_task_norm / (total_params ** 0.5))

        family_report: dict[str, dict] = {}
        max_effective_ratio = 0.0
        fam_anchor_scale = float(anchor_lambda)

        for fam, entries in self.families.items():
            if not entries:
                continue
            t_sq = torch.zeros((), device=device, dtype=torch.float32)
            a_sq = torch.zeros((), device=device, dtype=torch.float32)
            for name, param in entries:
                if not param.requires_grad:
                    continue
                gt = task_gradients.get(name)
                ga = raw_anchor_gradients.get(name)
                if gt is not None and ga is not None:
                    t_sq = t_sq + gt.detach().float().square().sum().to(device=device)
                    a_sq = a_sq + (fam_anchor_scale * ga.detach().float()).square().sum().to(device=device)
            t_norm, a_norm = [float(x) for x in torch.stack((t_sq, a_sq)).sqrt().tolist()]

            if t_norm <= task_floor or a_norm <= 0.0:
                status = "TASK_NEAR_ZERO" if t_norm <= task_floor else "ANCHOR_ZERO"
            else:
                raw_ratio = a_norm / max(t_norm, ANCHOR_GRAD_EPS)
                status = "CAPPED" if raw_ratio > self.rho else "WITHIN_BUDGET"

            eff_sq = torch.zeros((), device=device, dtype=torch.float32)
            for name, param in entries:
                if not param.requires_grad:
                    continue
                gt = task_gradients.get(name)
                ga = raw_anchor_gradients.get(name)
                if gt is None:
                    param.grad = None
                    continue
                if ga is None or t_norm <= task_floor or a_norm <= 0.0:
                    param.grad = gt.detach().to(dtype=param.dtype, device=param.device)
                    continue
                gt_f = gt.detach().float().to(device=param.device)
                ga_scaled = fam_anchor_scale * ga.detach().float().to(device=param.device)
                if param.ndim <= 1 and param.numel() <= 16:
                    # Element-wise cap prevents one active stage/gate sibling from overwhelming quiet siblings
                    gt_mag = gt_f.abs()
                    ga_mag = ga_scaled.abs()
                    elem_cap = torch.where(
                        gt_mag > task_floor,
                        (self.rho * gt_mag / ga_mag.clamp_min(ANCHOR_GRAD_EPS)).clamp(max=1.0),
                        torch.zeros_like(gt_mag),
                    )
                    scaled_a = ga_scaled * elem_cap
                else:
                    gt_p_norm = gt_f.square().sum().sqrt()
                    ga_p_norm = ga_scaled.square().sum().sqrt()
                    active = (gt_p_norm > task_floor) & (ga_p_norm > 0.0)
                    p_cap = torch.clamp((self.rho * gt_p_norm) / ga_p_norm.clamp_min(ANCHOR_GRAD_EPS), max=1.0)
                    scaled_a = torch.where(active, ga_scaled * p_cap, torch.zeros_like(ga_scaled))
                combined = gt_f + scaled_a
                eff_sq = eff_sq + scaled_a.square().sum().to(device=device)
                param.grad = combined.to(dtype=param.dtype)

            eff_norm = float(eff_sq.sqrt().item())
            eff_ratio = eff_norm / max(t_norm, ANCHOR_GRAD_EPS) if t_norm > task_floor else 0.0
            scale_factor = eff_norm / max(a_norm, ANCHOR_GRAD_EPS) if (t_norm > task_floor and a_norm > 0.0) else 0.0
            max_effective_ratio = max(max_effective_ratio, eff_ratio)
            family_report[fam] = {
                "status": status,
                "task_norm": t_norm,
                "raw_anchor_norm": a_norm,
                "effective_anchor_norm": eff_norm,
                "effective_ratio": eff_ratio,
                "scale_factor": scale_factor,
            }

        return {
            "rho": self.rho,
            "max_effective_ratio": max_effective_ratio,
            "families": family_report,
        }


def apply_tta_view(x: torch.Tensor, view: str) -> torch.Tensor:
    if view == "identity":
        return x
    if view == "hflip":
        return torch.flip(x, dims=(-1,))
    if view == "vflip":
        return torch.flip(x, dims=(-2,))
    if view == "hvflip":
        return torch.flip(x, dims=(-2, -1))
    raise ValueError(f"Unknown TTA view: {view!r}")


def compute_tta_distillation_loss(
    student_seg_probs: torch.Tensor,
    student_det_probs: torch.Tensor,
    teacher_seg_probs: torch.Tensor,
    teacher_det_probs: torch.Tensor,
    gt_mask: torch.Tensor,
) -> torch.Tensor:
    """Foreground & 5x5 boundary-weighted (1.0x) + background-regularized (0.25x) dense KL + image-level KL in FP32."""
    mask_f = (gt_mask > 0.5).float()
    dilated = F.max_pool2d(mask_f, kernel_size=5, stride=1, padding=2)
    eroded = -F.max_pool2d(-mask_f, kernel_size=5, stride=1, padding=2)
    boundary = (dilated - eroded).clamp(0.0, 1.0)
    # Normal/background regions get 0.25x dense-teacher KL regularization; lesion cores & 5x5 borders get 1.0x
    spatial_gate = (0.25 + 0.75 * torch.clamp(mask_f + boundary, max=1.0)).squeeze(1)  # [B, H, W]

    # Linear smoothing keeps gradients non-zero for saturated probability errors (unlike .clamp)
    s_seg = (student_seg_probs.float() + 1e-6) / (1.0 + 2e-6)
    t_seg = (teacher_seg_probs.detach().float() + 1e-6) / (1.0 + 2e-6)
    kl_map = (t_seg * (t_seg.log() - s_seg.log())).sum(dim=1)  # [B, H, W]
    gate_sum = spatial_gate.sum()
    if float(gate_sum.item()) > 0.0:
        loss_seg_distill = (kl_map * spatial_gate).sum() / gate_sum.clamp_min(1.0)
    else:
        loss_seg_distill = kl_map.sum() * 0.0

    s_det = (student_det_probs.float() + 1e-6) / (1.0 + 2e-6)
    t_det = (teacher_det_probs.detach().float() + 1e-6) / (1.0 + 2e-6)
    loss_det_distill = (t_det * (t_det.log() - s_det.log())).sum(dim=-1).mean()

    return loss_seg_distill + 0.5 * loss_det_distill
