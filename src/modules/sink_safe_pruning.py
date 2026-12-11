"""Module Group C (M3): Sink-Safe Two-Tier Sparse-ViT, Proportional +log(N), Carry-Forward Grid & Dual-Kernel Decoder."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gaussian_blur2d(
    x: torch.Tensor,
    kernel_size: int | tuple[int, int],
    sigma: float | tuple[float, float],
) -> torch.Tensor:
    """Separable reflect Gaussian blur implemented purely in PyTorch."""
    if isinstance(kernel_size, int):
        ky = kx = int(kernel_size)
    else:
        ky, kx = int(kernel_size[0]), int(kernel_size[1])
    if isinstance(sigma, (int, float)):
        sy = sx = float(sigma)
    else:
        sy, sx = float(sigma[0]), float(sigma[1])

    def _k1d(size: int, std: float) -> torch.Tensor:
        coords = torch.arange(size, device=x.device, dtype=x.dtype) - float(size // 2)
        vals = torch.exp(-coords.square() / (2.0 * std * std))
        return vals / vals.sum()

    ch = x.shape[1]
    kx_t = _k1d(kx, sx).reshape(1, 1, 1, kx).expand(ch, 1, 1, kx)
    ky_t = _k1d(ky, sy).reshape(1, 1, ky, 1).expand(ch, 1, ky, 1)
    out = F.pad(x, (kx // 2, kx // 2, 0, 0), mode="reflect")
    out = F.conv2d(out, kx_t, groups=ch)
    out = F.pad(out, (0, 0, ky // 2, ky // 2), mode="reflect")
    return F.conv2d(out, ky_t, groups=ch)


def _compute_sink_v7_geometry(
    patch_tokens: torch.Tensor,
    *,
    ratio_threshold: float = 4.5,
    neighbor_ratio_threshold: float = 1.8,
    extreme_norm_ratio: float = 10.0,
    max_cos_incoherence: float = 0.45,
    max_nbr_cos_incoherence: float = 0.65,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-token norms, median norm, raw spikes, spatial isolation, and cosine incoherence.

    Shared across Sink-V7 initial detection and multi-layer persistence tracking:
    - Zero-padded valid 3x3 neighbor counts ({3, 5, 8}) eliminate corner replicate self-copies.
    - Handles both 1-patch isolated spikes and 2-patch adjacent sink pairs while sparing >=3-patch 1D edges/blobs.
    - Replaces circular zero-shot rough_risk veto with feature directional cosine incoherence vs valid neighbors.
    """
    bsz, n_tokens, _ = patch_tokens.shape
    t_f = patch_tokens.detach().float()
    norms = t_f.norm(dim=-1)  # [B, N]
    med_norm = norms.median(dim=-1, keepdim=True).values.clamp_min(1e-6)  # [B, 1]
    raw_high = norms >= (float(ratio_threshold) * med_norm)

    if n_tokens < 9:
        ones_b = torch.ones_like(raw_high)
        return norms, med_norm, raw_high, ones_b, ones_b

    side = int(math.isqrt(n_tokens))
    if side * side != n_tokens:
        ones_b = torch.ones_like(raw_high)
        return norms, med_norm, raw_high, ones_b, ones_b

    dev = t_f.device
    k3 = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=dev)
    k5 = torch.ones((1, 1, 5, 5), dtype=torch.float32, device=dev)
    ones = torch.ones((bsz, 1, side, side), dtype=torch.float32, device=dev)
    cnt3 = (F.conv2d(ones, k3, padding=1) - 1.0).view(bsz, n_tokens).clamp_min(1.0)
    n2d = norms.view(bsz, 1, side, side)
    nbr_mean_3 = ((F.conv2d(n2d, k3, padding=1) - n2d).view(bsz, n_tokens) / cnt3).clamp_min(1e-6)

    h_raw = raw_high.float().view(bsz, 1, side, side)
    c3 = (F.conv2d(h_raw, k3, padding=1) - h_raw).view(bsz, n_tokens).round().long()
    c5_nbr = (F.conv2d(h_raw, k5, padding=2) - h_raw).view(bsz, n_tokens).round().long()
    bg_sum5 = F.conv2d(n2d * (1.0 - h_raw), k5, padding=2).view(bsz, n_tokens)
    bg_cnt5 = F.conv2d(1.0 - h_raw, k5, padding=2).view(bsz, n_tokens).clamp_min(1.0)
    nbr_bg5 = (bg_sum5 / bg_cnt5).clamp_min(1e-6)

    if float(neighbor_ratio_threshold) > 0.0:
        iso_1 = (c3 == 0) & (norms >= float(neighbor_ratio_threshold) * nbr_mean_3)
        iso_2 = (c3 == 1) & (c5_nbr <= 2) & (norms >= float(neighbor_ratio_threshold) * nbr_bg5)
        isolated = iso_1 | iso_2
    else:
        isolated = torch.ones_like(raw_high)

    # Symmetric 4-pair shifted 3x3 cosine incoherence against valid non-spike neighbors (halves GPU memory traffic)
    u_2d = F.normalize(t_f, dim=-1).view(bsz, side, side, -1)
    valid_2d = (1.0 - h_raw).squeeze(1) > 0.5
    cos_sum = torch.zeros((bsz, side, side), dtype=torch.float32, device=dev)
    cos_cnt = torch.zeros((bsz, side, side), dtype=torch.float32, device=dev)
    cos_max = torch.full((bsz, side, side), -2.0, dtype=torch.float32, device=dev)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        sy0, sy1 = max(0, -dy), side - max(0, dy)
        dy0, dy1 = max(0, dy), side - max(0, -dy)
        sx0, sx1 = max(0, -dx), side - max(0, dx)
        dx0, dx1 = max(0, dx), side - max(0, -dx)
        dot = (u_2d[:, dy0:dy1, dx0:dx1, :] * u_2d[:, sy0:sy1, sx0:sx1, :]).sum(dim=-1)
        vm_s = valid_2d[:, sy0:sy1, sx0:sx1]
        vm_d = valid_2d[:, dy0:dy1, dx0:dx1]
        cos_sum[:, dy0:dy1, dx0:dx1] += torch.where(vm_s, dot, 0.0)
        cos_cnt[:, dy0:dy1, dx0:dx1] += vm_s.float()
        cur_max_d = cos_max[:, dy0:dy1, dx0:dx1]
        cos_max[:, dy0:dy1, dx0:dx1] = torch.where(vm_s, torch.maximum(cur_max_d, dot), cur_max_d)
        cos_sum[:, sy0:sy1, sx0:sx1] += torch.where(vm_d, dot, 0.0)
        cos_cnt[:, sy0:sy1, sx0:sx1] += vm_d.float()
        cur_max_s = cos_max[:, sy0:sy1, sx0:sx1]
        cos_max[:, sy0:sy1, sx0:sx1] = torch.where(vm_d, torch.maximum(cur_max_s, dot), cur_max_s)

    cos_cnt_f = cos_cnt.view(bsz, n_tokens)
    has_nbr = cos_cnt_f > 0.0
    mean_cos = torch.where(has_nbr, cos_sum.view(bsz, n_tokens) / cos_cnt_f.clamp_min(1.0), 0.0)
    max_cos = torch.where(has_nbr, cos_max.view(bsz, n_tokens), 0.0)
    incoherent = ((mean_cos < float(max_cos_incoherence)) & (max_cos < float(max_nbr_cos_incoherence))) | (
        (norms >= float(extreme_norm_ratio) * med_norm) & (max_cos < 0.70)
    )
    return norms, med_norm, raw_high, isolated, incoherent


def select_sinks_from_geometry(
    geom: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    risk: torch.Tensor | None = None,
    max_sinks: int = 24,
    risk_veto_threshold: float = 0.72,
    extreme_norm_ratio: float = 10.0,
    trim_indices: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-max_sinks mask & optional tight indices from precomputed Sink-V7 geometry (zero duplicate scan)."""
    norms, med_norm, raw_high, isolated, incoherent = geom
    bsz, n_tokens = norms.shape
    cap = max(0, min(int(max_sinks), n_tokens))
    if cap == 0 or n_tokens == 0:
        return (
            torch.empty((bsz, 0), dtype=torch.long, device=norms.device),
            torch.zeros((bsz, n_tokens), dtype=torch.bool, device=norms.device),
        )
    raw_spike = raw_high & isolated & incoherent
    if risk is not None:
        r_f = risk.detach().float().clamp(0.0, 1.0)
        veto = (r_f > float(risk_veto_threshold)) & (norms < float(extreme_norm_ratio) * med_norm)
        eligible = raw_spike & (~veto)
    else:
        eligible = raw_spike

    masked_norms = norms.masked_fill(~eligible, -1.0)
    top_vals, top_idx = torch.topk(masked_norms, k=cap, dim=-1)
    valid_top = top_vals > 0.0
    sink_mask = torch.zeros((bsz, n_tokens), dtype=torch.bool, device=norms.device)
    sink_mask.scatter_(1, top_idx, valid_top)
    if not trim_indices:
        sink_indices = torch.where(valid_top, top_idx, torch.full_like(top_idx, -1))
        return sink_indices, sink_mask
    max_active = int(valid_top.sum(dim=1).max().item())
    if max_active == 0:
        sink_indices = torch.empty((bsz, 0), dtype=torch.long, device=norms.device)
    else:
        sink_indices = torch.where(
            valid_top[:, :max_active],
            top_idx[:, :max_active],
            torch.full((bsz, max_active), -1, dtype=torch.long, device=norms.device),
        )
    return sink_indices, sink_mask


def identify_norm_sink_tokens(
    patch_tokens: torch.Tensor,
    risk: torch.Tensor | None = None,
    num_sinks: int = 4,
    *,
    ratio_threshold: float | None = 4.5,
    max_sinks: int | None = 24,
    risk_veto_threshold: float = 0.72,
    extreme_norm_ratio: float = 10.0,
    neighbor_ratio_threshold: float = 1.8,
    max_cos_incoherence: float = 0.45,
    max_nbr_cos_incoherence: float = 0.65,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Identify isolated 1-patch/2-patch norm-outlier ViT sink tokens via Sink-V7 geometry."""
    bsz, n_tokens, _ = patch_tokens.shape
    norms = patch_tokens.detach().float().norm(dim=-1)  # [B, N]

    if ratio_threshold is None:
        sink_score = norms * (1.0 - 0.8 * risk.detach().float().clamp(0.0, 1.0)) if risk is not None else norms
        m = max(0, min(int(num_sinks), n_tokens))
        if m == 0:
            return (
                torch.empty((bsz, 0), dtype=torch.long, device=patch_tokens.device),
                torch.zeros((bsz, n_tokens), dtype=torch.bool, device=patch_tokens.device),
            )
        _, sink_indices = torch.topk(sink_score, k=m, dim=-1)
        sink_mask = torch.zeros((bsz, n_tokens), dtype=torch.bool, device=patch_tokens.device)
        sink_mask.scatter_(1, sink_indices, True)
        return sink_indices, sink_mask

    cap = max(0, min(int(max_sinks if max_sinks is not None else num_sinks), n_tokens))
    geom = _compute_sink_v7_geometry(
        patch_tokens,
        ratio_threshold=float(ratio_threshold),
        neighbor_ratio_threshold=float(neighbor_ratio_threshold),
        extreme_norm_ratio=float(extreme_norm_ratio),
        max_cos_incoherence=float(max_cos_incoherence),
        max_nbr_cos_incoherence=float(max_nbr_cos_incoherence),
    )
    return select_sinks_from_geometry(
        geom,
        risk=risk,
        max_sinks=cap,
        risk_veto_threshold=float(risk_veto_threshold),
        extreme_norm_ratio=float(extreme_norm_ratio),
        trim_indices=True,
    )


@torch.no_grad()
def compute_soft_dustbin_weights(
    tokens_bnd: torch.Tensor,
    sink_mask: torch.Tensor,
    grid_side: int = 37,
) -> torch.Tensor:
    """SALAD-inspired parameter-free Soft-Routed Dustbin weights in [0, 1] (0.90 max on dead border, 1.0 on sinks).

    Used ONLY to downweight sinks & uniform dead outer scan borders from normal_proto and det_pool denominators
    while keeping 100% of spatial seg_out predictions untouched (preserving industrial edge/notch anomalies).
    """
    bsz, n_tokens, _ = tokens_bnd.shape
    side = int(grid_side)
    if side * side != n_tokens or side < 3:
        return sink_mask.float()

    dev = tokens_bnd.device
    yy = torch.arange(side, device=dev, dtype=torch.float32).view(side, 1).expand(side, side)
    xx = torch.arange(side, device=dev, dtype=torch.float32).view(1, side).expand(side, side)
    dist_edge = torch.minimum(torch.minimum(yy, float(side - 1) - yy), torch.minimum(xx, float(side - 1) - xx))
    border_prior = torch.exp(-dist_edge / 4.0).view(1, n_tokens)  # [1, N]

    u_flat = F.normalize(tokens_bnd.detach().float(), dim=-1)  # [B, N, D]
    u_2d = u_flat.view(bsz, side, side, -1)
    cos_sum = torch.zeros((bsz, side, side), dtype=torch.float32, device=dev)
    cos_cnt = torch.zeros((bsz, side, side), dtype=torch.float32, device=dev)
    for dy, dx in ((0, 1), (1, 0)):
        sy0, sy1 = 0, side - dy
        dy0, dy1 = dy, side
        sx0, sx1 = 0, side - dx
        dx0, dx1 = dx, side
        dot = (u_2d[:, dy0:dy1, dx0:dx1, :] * u_2d[:, sy0:sy1, sx0:sx1, :]).sum(dim=-1)
        cos_sum[:, dy0:dy1, dx0:dx1] += dot
        cos_cnt[:, dy0:dy1, dx0:dx1] += 1.0
        cos_sum[:, sy0:sy1, sx0:sx1] += dot
        cos_cnt[:, sy0:sy1, sx0:sx1] += 1.0
    mean_nbr_cos = (cos_sum / cos_cnt.clamp_min(1.0)).view(bsz, n_tokens)
    local_disp = (1.0 - mean_nbr_cos).clamp(0.0, 2.0)

    # Sync-free border-mode similarity guard
    outer_ring = (dist_edge.view(1, n_tokens) < 0.5) & (~sink_mask)
    has_outer = outer_ring.any(dim=1, keepdim=True)
    ring_med_disp = torch.where(outer_ring, local_disp, torch.full_like(local_disp, 2.0)).median(dim=1, keepdim=True).values
    flat_outer = outer_ring & (local_disp <= ring_med_disp + 0.05)
    ref_mask = torch.where(flat_outer.any(dim=1, keepdim=True), flat_outer, outer_ring)
    u_border_mode = F.normalize((u_flat * ref_mask.float().unsqueeze(-1)).sum(dim=1, keepdim=True), dim=-1)
    cos_border = (u_flat * u_border_mode).sum(dim=-1).clamp(0.0, 1.0)
    border_mode_gate = torch.where(has_outer, torch.sigmoid(6.0 * (cos_border - 0.65)), torch.ones_like(local_disp))

    raw_border_dust = (border_prior * torch.exp(-12.0 * local_disp) * border_mode_gate).clamp(0.0, 0.90)
    non_sink = ~sink_mask
    keep_ns = (1.0 - raw_border_dust) * non_sink.float()
    min_keep = torch.minimum(torch.full((bsz, 1), 16.0, device=dev), non_sink.float().sum(dim=1, keepdim=True).clamp_min(1.0))
    cur_keep = keep_ns.sum(dim=1, keepdim=True).clamp_min(1e-6)
    # If too much of the map was considered border-flat, scale down non-sink dustbin uniformly
    scale_down = torch.where(
        cur_keep < min_keep,
        (non_sink.float().sum(dim=1, keepdim=True) - min_keep) / (non_sink.float().sum(dim=1, keepdim=True) - cur_keep).clamp_min(1e-6),
        torch.ones_like(cur_keep),
    ).clamp(0.0, 1.0)
    ns_dust = raw_border_dust * scale_down
    return torch.where(sink_mask, torch.ones_like(ns_dust), ns_dust)


@torch.no_grad()
def _batched_spherical_kmeans(
    u_bnd: torch.Tensor,
    valid_mask: torch.Tensor,
    n_clusters: int = 4,
    n_iters: int = 3,
    init_mode: str = "farthest",
    sort_scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync GPU batched cosine Spherical K-Means over [B, N, D] valid positions -> (mu, assign, cluster_masks)."""
    bsz, n_tok, _ = u_bnd.shape
    m = max(1, int(n_clusters))
    dev = u_bnd.device
    v_f = valid_mask.float()
    b_idx = torch.arange(bsz, device=dev)

    if init_mode == "quantile" and sort_scores is not None:
        s_masked = sort_scores.float().masked_fill(~valid_mask, float("inf"))
        order = torch.argsort(s_masked, dim=1, descending=False)
        n_val = valid_mask.sum(dim=1).clamp_min(1).unsqueeze(1)
        fracs = torch.tensor([(2 * ci + 1) / (2.0 * m) for ci in range(m)], device=dev, dtype=torch.float32)
        pos_bm = torch.minimum((n_val.float() * fracs.unsqueeze(0)).long(), n_val - 1).clamp_min(0)
        seed_idx = torch.gather(order, dim=1, index=pos_bm)
        mu = F.normalize(torch.gather(u_bnd, 1, seed_idx.unsqueeze(-1).expand(-1, -1, u_bnd.shape[-1])), dim=-1)
    else:
        g_mean = F.normalize((u_bnd * v_f.unsqueeze(-1)).sum(dim=1, keepdim=True), dim=-1)
        sim0 = (u_bnd * g_mean).sum(dim=-1).masked_fill(~valid_mask, float("-inf"))
        idx0 = sim0.argmax(dim=1)
        c_cur = u_bnd[b_idx, idx0]
        centers = [c_cur]
        max_sim = (u_bnd * c_cur.unsqueeze(1)).sum(dim=-1)
        for _ in range(1, m):
            next_idx = max_sim.masked_fill(~valid_mask, float("inf")).argmin(dim=1)
            c_cur = u_bnd[b_idx, next_idx]
            centers.append(c_cur)
            max_sim = torch.maximum(max_sim, (u_bnd * c_cur.unsqueeze(1)).sum(dim=-1))
        mu = F.normalize(torch.stack(centers, dim=1), dim=-1)  # [B, M, D]

    for _ in range(int(n_iters)):
        sims = torch.bmm(u_bnd, mu.transpose(1, 2))  # [B, N, M]
        assign = sims.argmax(dim=-1)
        one_hot = F.one_hot(assign, num_classes=m).to(dtype=u_bnd.dtype) * v_f.unsqueeze(-1)
        cnt_bm = one_hot.sum(dim=1)
        sum_bmd = torch.bmm(one_hot.transpose(1, 2), u_bnd)
        new_mu = F.normalize(sum_bmd, dim=-1)
        mu = torch.where((cnt_bm > 0.5).unsqueeze(-1), new_mu, mu)

    assign = torch.bmm(u_bnd, mu.transpose(1, 2)).argmax(dim=-1)
    one_hot_f = F.one_hot(assign, num_classes=m) & valid_mask.unsqueeze(-1)
    cluster_masks = one_hot_f.permute(0, 2, 1).contiguous()  # [B, M, N]
    return mu, assign, cluster_masks


@torch.no_grad()
def compute_normal_bank_vlad_residual(
    tokens_bnd: torch.Tensor,
    sink_mask: torch.Tensor,
    prelim_risk: torch.Tensor,
    w_dust: torch.Tensor | None = None,
    *,
    n_clusters: int = 4,
    safe_fraction: float = 0.75,
    n_iters: int = 3,
    grid_side: int = 37,
) -> tuple[torch.Tensor, torch.Tensor]:
    """AnyLoc-inspired 75% Normal-Bank Spherical VLAD residual (zero CPU-GPU sync batched GPU implementation)."""
    bsz, n_tokens, _ = tokens_bnd.shape
    dev = tokens_bnd.device
    u_all = F.normalize(inpaint_sink_tokens_3x3(tokens_bnd.detach().float(), sink_mask, renormalize=False), dim=-1)
    risk_f = prelim_risk.detach().float()

    valid = ~sink_mask
    if w_dust is not None:
        cand = valid & (w_dust.float() < 0.75)
        use_cand = cand.sum(dim=1, keepdim=True) >= max(n_clusters * 2, 16)
        valid = torch.where(use_cand, cand, valid)

    v_cnt = valid.sum(dim=1, keepdim=True)
    has_valid = v_cnt > 0
    min_k = torch.minimum(torch.full_like(v_cnt, n_clusters), v_cnt.clamp_min(1))
    k_bank = torch.maximum(min_k, torch.round(float(safe_fraction) * v_cnt.float()).long())

    risk_masked = risk_f.masked_fill(~valid, float("inf"))
    order = torch.argsort(risk_masked, dim=1, descending=False)
    rank_in_order = torch.arange(n_tokens, device=dev).unsqueeze(0) < k_bank
    bank_mask = torch.zeros_like(valid).scatter_(1, order, rank_in_order) & valid

    mu_b, _, c_masks = _batched_spherical_kmeans(
        u_all,
        bank_mask,
        n_clusters=n_clusters,
        n_iters=n_iters,
        init_mode="quantile",
        sort_scores=risk_f,
    )
    counts = c_masks.sum(dim=2)  # [B, M]
    min_support = (0.04 * k_bank.float()).clamp_min(3.0)
    keep_c = counts >= min_support
    best_c = F.one_hot(counts.argmax(dim=1), num_classes=n_clusters).bool()
    keep_c = keep_c | ((~keep_c.any(dim=1, keepdim=True)) & best_c)

    sims = torch.bmm(u_all, mu_b.transpose(1, 2))  # [B, N, M]
    sims = sims.masked_fill(~keep_c.unsqueeze(1), -2.0)
    raw_res = torch.where(has_valid, (1.0 - sims.amax(dim=-1)).clamp(0.0, 2.0), torch.zeros((bsz, n_tokens), device=dev))
    raw_res = raw_res.masked_fill(sink_mask, 0.0)

    side = int(grid_side)
    if side * side == n_tokens and side >= 3:
        non_sink_f = (~sink_mask).float().view(bsz, 1, side, side)
        r_2d = raw_res.view(bsz, 1, side, side) * non_sink_f
        k3 = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=dev)
        cnt = F.conv2d(non_sink_f, k3, padding=1).clamp_min(1.0)
        sm = (F.conv2d(r_2d, k3, padding=1) / cnt).view(bsz, n_tokens)
        raw_res = torch.where(sink_mask, torch.zeros_like(sm), sm)

    masked_r = raw_res.masked_fill(sink_mask, float("nan"))
    med_v = torch.nanmedian(masked_r, dim=1, keepdim=True).values
    med_v = torch.where(torch.isfinite(med_v), med_v, torch.zeros_like(med_v))
    mad_v = torch.nanmedian((masked_r - med_v).abs(), dim=1, keepdim=True).values * 1.4826
    mad_v = torch.where(torch.isfinite(mad_v), mad_v, torch.zeros_like(mad_v))
    scale = torch.clamp(mad_v, min=0.05)
    margin_v = torch.maximum(med_v + 1.5 * scale, torch.full_like(med_v, 0.08))
    z_out = (F.relu(raw_res - margin_v) / scale).clamp(0.0, 4.0)
    z_out = torch.where(has_valid & (~sink_mask), z_out, torch.zeros_like(z_out))
    r01_out = (z_out / 4.0).clamp(0.0, 1.0)
    return z_out, r01_out


def compute_prop2_variance_scores(
    tokens_bnd: torch.Tensor,
    sink_mask: torch.Tensor,
    w_dust: torch.Tensor | None = None,
) -> torch.Tensor:
    """Proposition-2 Variance-Minimizing patch distinctiveness d_glob(i) = 1 - cos(u_i, u_mean_non_sink).

    Excludes sinks and downweights soft-dustbin border regions so dead borders never waste Sparse-ViT budget.
    """
    clean = inpaint_sink_tokens_3x3(tokens_bnd.detach(), sink_mask, renormalize=False)
    u = F.normalize(clean.float(), dim=-1)  # [B, N, D]
    ns = (~sink_mask).float()
    if w_dust is not None:
        w_keep = (1.0 - w_dust.detach().float()).clamp(0.05, 1.0)
        w_mean = (ns * w_keep).unsqueeze(-1)
    else:
        w_mean = ns.unsqueeze(-1)
    g_mean = F.normalize((u * w_mean).sum(dim=1, keepdim=True) / w_mean.sum(dim=1, keepdim=True).clamp_min(1.0), dim=-1)
    d_glob = (1.0 - (u * g_mean).sum(dim=-1)).masked_fill(sink_mask, 0.0)
    lo = d_glob.masked_fill(sink_mask, float("inf")).amin(dim=-1, keepdim=True)
    hi = d_glob.masked_fill(sink_mask, float("-inf")).amax(dim=-1, keepdim=True)
    valid_range = torch.isfinite(lo) & torch.isfinite(hi)
    span = (hi - lo).clamp_min(1e-6)
    normed = torch.where(valid_range, ((d_glob - lo) / span).clamp(0.0, 1.0), torch.zeros_like(d_glob))
    if w_dust is not None:
        normed = normed * (1.0 - 0.6 * w_dust.detach().float()).clamp(0.0, 1.0)
    return normed.masked_fill(sink_mask, 0.0)


def score_patches_for_pruning(
    salience: torch.Tensor,
    grid_side: int = 37,
    coverage_stride: int = 6,
    coverage_bonus: float = 0.25,
) -> torch.Tensor:
    """Apply 3x3 morphological dilation + uniform spatial anchor bonus to Stage-1 salience [B, N]."""
    bsz, n_tokens = salience.shape
    if grid_side * grid_side != n_tokens:
        raise ValueError(f"Expected {grid_side*grid_side} tokens, got {n_tokens}")

    s_map = salience.view(bsz, 1, grid_side, grid_side)
    dilated = F.max_pool2d(s_map, kernel_size=3, stride=1, padding=1).view(bsz, n_tokens)

    anchor_mask = torch.zeros((grid_side, grid_side), device=salience.device, dtype=salience.dtype)
    anchor_mask[::coverage_stride, ::coverage_stride] = float(coverage_bonus)
    # Tiny continuous tie-breaker prevents top-k flips on 3x3 max-pool plateaus under ~1e-7 reparam rounding.
    return dilated + 1e-3 * salience + anchor_mask.reshape(1, n_tokens)


def select_keep_indices(
    priority_scores: torch.Tensor,
    sink_mask: torch.Tensor,
    keep_count: int,
    candidate_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select fixed-budget kept patch indices while guaranteeing all sink tokens are preserved."""
    bsz, n_tokens = priority_scores.shape
    k = max(1, min(int(keep_count), n_tokens))
    eff = priority_scores.detach().float().clone()
    if candidate_mask is not None:
        eff = eff.masked_fill(~candidate_mask, -1e6)
    eff = eff.masked_fill(sink_mask, 1e6)
    _, top_idx = torch.topk(eff, k=k, dim=-1)
    keep_indices, _ = torch.sort(top_idx, dim=-1)
    keep_mask = torch.zeros((bsz, n_tokens), dtype=torch.bool, device=priority_scores.device)
    keep_mask.scatter_(1, keep_indices, True)
    return keep_indices, keep_mask


def _quadrant_cluster_masks(n_total: int, device: torch.device) -> torch.Tensor:
    """Return [4, N] boolean quadrant indicator masks on the square patch grid."""
    side = int(math.isqrt(n_total))
    if side * side != n_total:
        raise ValueError(f"Expected square grid for clustered BG, got {n_total}")
    half = side // 2
    yy = torch.arange(side, device=device).view(side, 1).expand(side, side)
    xx = torch.arange(side, device=device).view(1, side).expand(side, side)
    q0 = (yy < half) & (xx < half)
    q1 = (yy < half) & (xx >= half)
    q2 = (yy >= half) & (xx < half)
    q3 = (yy >= half) & (xx >= half)
    return torch.stack([q0, q1, q2, q3], dim=0).reshape(4, n_total)


def gather_tokens_with_merged_bg(
    cls_token: torch.Tensor,
    patch_grid: torch.Tensor,
    keep_indices: torch.Tensor,
    keep_mask: torch.Tensor,
    sink_mask: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Pack [CLS, kept_patches..., 1 merged_bg_token] in [L, B, D] layout and return N_merged."""
    n_total, _, dim = patch_grid.shape
    grid_bnd = patch_grid.permute(1, 0, 2)  # [B, N, D]
    kept = torch.gather(
        grid_bnd,
        dim=1,
        index=keep_indices.unsqueeze(-1).expand(-1, -1, dim),
    )  # [B, K, D]

    prune_mask = (~keep_mask) & (~sink_mask)  # [B, N]
    n_merged = int(n_total - keep_indices.shape[1])
    if n_merged <= 0:
        seq = torch.cat([cls_token, kept.permute(1, 0, 2)], dim=0)
        return seq, 0

    prune_w = prune_mask.unsqueeze(-1).to(dtype=grid_bnd.dtype)
    bg_sum = (grid_bnd * prune_w).sum(dim=1, keepdim=True)
    bg_count = prune_w.sum(dim=1, keepdim=True).clamp_min(1.0)
    merged_bg = bg_sum / bg_count  # [B, 1, D]

    seq_bnd = torch.cat([kept, merged_bg], dim=1)  # [B, K+1, D]
    seq_lbd = torch.cat([cls_token, seq_bnd.permute(1, 0, 2)], dim=0)  # [1+K+1, B, D]
    return seq_lbd, n_merged


def gather_tokens_with_bg_clusters(
    cls_token: torch.Tensor,
    patch_grid: torch.Tensor,
    keep_indices: torch.Tensor,
    keep_mask: torch.Tensor,
    sink_mask: torch.Tensor,
    n_bg_clusters: int = 1,
    *,
    bg_cluster_mode: str = "spherical_kmeans",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Pack [CLS, kept_patches..., M merged_bg_tokens] with per-sample counts [B, M]."""
    if int(n_bg_clusters) not in (1, 4):
        raise ValueError(f"n_bg_clusters must be 1 or 4, got {n_bg_clusters}")
    if bg_cluster_mode not in ("spherical_kmeans", "quadrant"):
        raise ValueError(f"Unsupported bg_cluster_mode={bg_cluster_mode!r}")
    n_total, bsz, dim = patch_grid.shape
    if int(n_bg_clusters) == 1:
        seq_lbd, n_merged = gather_tokens_with_merged_bg(cls_token, patch_grid, keep_indices, keep_mask, sink_mask)
        if n_merged <= 0:
            return seq_lbd, torch.zeros((bsz, 0), dtype=torch.long, device=patch_grid.device), None
        counts = ((~keep_mask) & (~sink_mask)).sum(dim=1, keepdim=True).long()
        return seq_lbd, counts, None

    grid_bnd = patch_grid.permute(1, 0, 2)  # [B, N, D]
    kept = torch.gather(
        grid_bnd,
        dim=1,
        index=keep_indices.unsqueeze(-1).expand(-1, -1, dim),
    )
    prune_mask = (~keep_mask) & (~sink_mask)  # [B, N]
    if int(n_total - keep_indices.shape[1]) <= 0:
        seq = torch.cat([cls_token, kept.permute(1, 0, 2)], dim=0)
        return seq, torch.zeros((bsz, 0), dtype=torch.long, device=patch_grid.device), None

    if bg_cluster_mode == "quadrant":
        q_masks = _quadrant_cluster_masks(n_total, patch_grid.device)  # [4, N]
        cluster_masks = prune_mask.unsqueeze(1) & q_masks.unsqueeze(0)  # [B, 4, N]
    else:
        u_bnd = F.normalize(grid_bnd.detach().float(), dim=-1)
        _, _, cluster_masks = _batched_spherical_kmeans(
            u_bnd, prune_mask, n_clusters=4, n_iters=3, init_mode="farthest"
        )

    c_w = cluster_masks.unsqueeze(-1).to(dtype=grid_bnd.dtype)  # [B, 4, N, 1]
    bg_sums = (grid_bnd.unsqueeze(1) * c_w).sum(dim=2)  # [B, 4, D]
    counts = cluster_masks.sum(dim=2).long()  # [B, 4]
    merged_bgs = bg_sums / counts.unsqueeze(-1).to(dtype=grid_bnd.dtype).clamp_min(1.0)
    seq_bnd = torch.cat([kept, merged_bgs], dim=1)  # [B, K+4, D]
    seq_lbd = torch.cat([cls_token, seq_bnd.permute(1, 0, 2)], dim=0)
    return seq_lbd, counts, cluster_masks


def build_proportional_attn_mask(
    seq_len: int,
    n_merged: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Construct additive 2D attention bias [L, L] adding +log(N_merged) to merged BG key column."""
    if n_merged <= 1:
        return None
    mask = torch.zeros((seq_len, seq_len), device=device, dtype=dtype)
    mask[:, -1] = math.log(float(n_merged))
    return mask


def build_proportional_attn_mask_batched(
    seq_len: int,
    bg_counts: torch.Tensor,
    *,
    num_heads: int,
    sink_key_mask: torch.Tensor | None = None,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    expand_heads: bool = True,
) -> torch.Tensor | None:
    """Build [L, L], [B, 1, L, L], or [B*H, L, L] additive bias mask for 1/M BG tokens & sink key masking."""
    bsz, n_bg = bg_counts.shape
    if n_bg == 0 and sink_key_mask is None:
        return None
    if n_bg == 1 and sink_key_mask is None and expand_heads:
        unique_vals = torch.unique(bg_counts[:, 0])
        if unique_vals.numel() == 1:
            return build_proportional_attn_mask(seq_len, int(unique_vals[0].item()), device=device, dtype=dtype)

    mask_b = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=torch.float32)
    if n_bg > 0:
        col_start = seq_len - n_bg
        c = bg_counts.float()  # [B, n_bg]
        bias = torch.where(c > 0, torch.log(c.clamp_min(1.0)), torch.full_like(c, -1e9))
        mask_b[:, :, :, col_start:] = bias.view(bsz, 1, 1, n_bg)
    if sink_key_mask is not None:
        # sink_key_mask covers the kept slots [1 : 1+K]; suppress sink keys for sparse queries
        k_len = sink_key_mask.shape[1]
        sink_cols = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        sink_cols[:, 1:1 + k_len] = sink_key_mask
        mask_b = mask_b.masked_fill(sink_cols.view(bsz, 1, 1, seq_len), -1e9)
    if not expand_heads:
        return mask_b.to(dtype=dtype)
    mask_bh = mask_b.expand(bsz, num_heads, seq_len, seq_len).reshape(bsz * num_heads, seq_len, seq_len)
    return mask_bh.to(dtype=dtype)


def scatter_carry_forward_grid(
    prev_grid: torch.Tensor,
    sparse_patch_tokens: torch.Tensor,
    keep_indices: torch.Tensor,
) -> torch.Tensor:
    """Scatter updated active tokens back into the dense [N, B, D] carry-forward grid."""
    _, bsz, dim = prev_grid.shape
    out_bnd = prev_grid.permute(1, 0, 2).clone()
    active_bnd = sparse_patch_tokens.permute(1, 0, 2)  # [B, K, D]
    out_bnd.scatter_(
        dim=1,
        index=keep_indices.unsqueeze(-1).expand(-1, -1, dim),
        src=active_bnd,
    )
    return out_bnd.permute(1, 0, 2).contiguous()


def propagate_merged_bg_delta(
    carry_grid: torch.Tensor,
    prev_merged_bg: torch.Tensor,
    cur_merged_bg: torch.Tensor,
    keep_mask: torch.Tensor,
    sink_mask: torch.Tensor,
    cluster_masks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply merged-BG transformer update delta ONLY to pruned non-sink background patches."""
    delta = cur_merged_bg - prev_merged_bg  # [M, B, D]
    prune_mask = (~keep_mask) & (~sink_mask)  # [B, N]
    out_bnd = carry_grid.permute(1, 0, 2).clone()  # [B, N, D]
    delta_bmd = delta.permute(1, 0, 2).to(dtype=out_bnd.dtype)  # [B, M, D]
    if cluster_masks is None or delta_bmd.shape[1] == 1:
        d_vec = delta_bmd[:, 0:1, :]  # [B, 1, D]
        out_bnd = out_bnd + d_vec * prune_mask.unsqueeze(-1).to(dtype=out_bnd.dtype)
    else:
        # cluster_masks: [B, M, N]
        cm = (cluster_masks & prune_mask.unsqueeze(1)).to(dtype=out_bnd.dtype)
        add_bnd = torch.einsum("bmn,bmd->bnd", cm, delta_bmd)
        out_bnd = out_bnd + add_bnd
    return out_bnd.permute(1, 0, 2).contiguous()


def forward_resblock_fp32_attn(
    block: nn.Module,
    x: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    *,
    need_weights: bool = False,
    return_vv_delta: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Execute CLIP ResidualAttentionBlock with exact FP32 attention logits & softmax.

    Prevents BF16/FP16 mantissa truncation on +log(N_merged) attention bias while keeping
    identical algebra to OpenCLIP ResidualAttentionBlock without modifying ACD-CLIP-Plus.
    When return_vv_delta=True, also returns the 0-param V-V attention output delta (no MLP)
    reusing the same `v` tensor and `block.attn.out_proj`.
    """
    q_x = block.ln_1(x)
    seq_len, bsz, embed_dim = q_x.shape
    num_heads = block.attn.num_heads
    head_dim = embed_dim // num_heads

    qkv = F.linear(q_x, block.attn.in_proj_weight, block.attn.in_proj_bias)
    qkv = qkv.view(seq_len, bsz, 3, num_heads, head_dim)
    q = qkv[:, :, 0].permute(1, 2, 0, 3)  # [B, H, L, d_h]
    k = qkv[:, :, 1].permute(1, 2, 0, 3)
    v = qkv[:, :, 2].permute(1, 2, 0, 3)

    vv_delta: torch.Tensor | None = None
    if attn_mask is None and not need_weights:
        # Blocks 1-24 dense path: native autocast SDPA unlocks BF16 FlashAttention2 on CUDA
        attn_out_bhld = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
        ).to(dtype=q_x.dtype)
        attn_weights = None
        if return_vv_delta:
            vv_bhld = F.scaled_dot_product_attention(
                v, v, v, attn_mask=None, dropout_p=0.0, is_causal=False
            ).to(dtype=q_x.dtype)
            vv_lbd = vv_bhld.permute(2, 0, 1, 3).contiguous().view(seq_len, bsz, embed_dim)
            vv_delta = block.ls_1(block.attn.out_proj(vv_lbd))
    else:
        # Disable outer AMP autocast strictly around +log(N_merged) / diagnostic FP32 attention.
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            q_f, k_f, v_f = q.float(), k.float(), v.float()
            m_f = None
            if attn_mask is not None:
                m_f = attn_mask.float()
                if m_f.ndim == 2:
                    m_f = m_f.unsqueeze(0).unsqueeze(0)
                elif m_f.ndim == 3:
                    m_f = m_f.view(bsz, num_heads, seq_len, seq_len)
            if not need_weights:
                attn_out_bhld = F.scaled_dot_product_attention(
                    q_f, k_f, v_f, attn_mask=m_f, dropout_p=0.0, is_causal=False
                ).to(dtype=q_x.dtype)
                attn_weights = None
            else:
                scale = float(head_dim) ** -0.5
                scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale
                if m_f is not None:
                    scores = scores + m_f
                probs = F.softmax(scores, dim=-1)
                attn_out_bhld = torch.matmul(probs, v_f).to(dtype=q_x.dtype)
                attn_weights = probs.mean(dim=1)
            if return_vv_delta:
                vv_bhld = F.scaled_dot_product_attention(
                    v_f, v_f, v_f, attn_mask=m_f, dropout_p=0.0, is_causal=False
                ).to(dtype=q_x.dtype)
                vv_lbd = vv_bhld.permute(2, 0, 1, 3).contiguous().view(seq_len, bsz, embed_dim)
                vv_delta = block.ls_1(block.attn.out_proj(vv_lbd))

    attn_lbd = attn_out_bhld.permute(2, 0, 1, 3).contiguous().view(seq_len, bsz, embed_dim)
    tmp = block.attn.out_proj(attn_lbd)
    x_mid = x + block.ls_1(tmp)
    x_out = x_mid + block.ls_2(block.mlp(block.ln_2(x_mid)))
    if return_vv_delta:
        assert vv_delta is not None
        return x_out, attn_weights, vv_delta
    return x_out, attn_weights


def inpaint_sink_tokens_3x3(
    tokens_bnd: torch.Tensor,
    sink_mask: torch.Tensor,
    *,
    renormalize: bool = False,
) -> torch.Tensor:
    """Replace sink positions exclusively with the mean of non-sink 3x3 spatial neighbors."""
    if not bool(sink_mask.any()):
        return tokens_bnd

    bsz, n_tokens, dim = tokens_bnd.shape
    side = int(math.isqrt(n_tokens))
    if side * side != n_tokens:
        raise ValueError(f"Expected square grid, got {n_tokens}")

    non_sink = (~sink_mask).to(dtype=tokens_bnd.dtype)  # [B, N]
    zeroed = torch.where(sink_mask.unsqueeze(-1), torch.zeros_like(tokens_bnd), tokens_bnd)  # exact 0 & FP16 safe

    feat_2d = zeroed.permute(0, 2, 1).contiguous().view(bsz, dim, side, side)
    valid_2d = non_sink.view(bsz, 1, side, side)

    # Compute raw valid neighbor count BEFORE clamping denominator so 4-corner sinks fall back cleanly
    feat_sum = F.avg_pool2d(feat_2d, kernel_size=3, stride=1, padding=1, divisor_override=1)
    raw_cnt = F.avg_pool2d(valid_2d, kernel_size=3, stride=1, padding=1, divisor_override=1)
    inpainted_2d = feat_sum / raw_cnt.clamp_min(1.0)

    # [B, 1, D] global mean over all non-sink tokens in FP32 with explicit [B, 1, 1] divisor
    global_mean = (
        zeroed.float().sum(dim=1, keepdim=True)
        / non_sink.float().sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1.0)
    ).to(dtype=tokens_bnd.dtype)
    inpainted = inpainted_2d.view(bsz, dim, n_tokens).permute(0, 2, 1).contiguous()
    no_valid_nbr = raw_cnt.view(bsz, 1, n_tokens).permute(0, 2, 1) <= 0.0
    if bool(no_valid_nbr.any()):
        inpainted = torch.where(no_valid_nbr, global_mean.expand_as(inpainted), inpainted)

    if renormalize:
        inpainted = F.normalize(inpainted, dim=-1)

    return torch.where(sink_mask.unsqueeze(-1), inpainted, zeroed)


def sink_excluded_hybrid_det_pool(
    det_tokens_bnd: torch.Tensor,
    sink_mask: torch.Tensor,
    salience: torch.Tensor,
    topk: int = 68,
) -> torch.Tensor:
    """Sink-excluded hybrid detection pooling: 0.5 * non_sink_mean + 0.5 * topk_non_sink_mean."""
    bsz, n_tokens, dim = det_tokens_bnd.shape
    det_norm = F.normalize(det_tokens_bnd, dim=-1)
    all_sinks = sink_mask.all(dim=-1, keepdim=True)
    eff_sink = sink_mask & (~all_sinks)
    non_sink = (~eff_sink).to(dtype=det_norm.dtype)
    det_clean = torch.where(eff_sink.unsqueeze(-1), torch.zeros_like(det_norm), det_norm)

    mean_pool = det_clean.sum(dim=1) / non_sink.sum(dim=1, keepdim=True).clamp_min(1.0)

    k = max(1, min(int(topk), int(non_sink.sum(dim=1).min().item())))
    sal_clean = salience.detach().float().masked_fill(eff_sink, float("-inf"))
    _, top_idx = torch.topk(sal_clean, k=k, dim=-1)
    top_feats = torch.gather(det_clean, dim=1, index=top_idx.unsqueeze(-1).expand(-1, -1, dim))
    topk_pool = top_feats.mean(dim=1)

    return F.normalize(0.5 * mean_pool + 0.5 * topk_pool, dim=-1)


def sink_excluded_gap_det_pool(
    det_tokens_bnd: torch.Tensor,
    sink_mask: torch.Tensor,
) -> torch.Tensor:
    """Sink-excluded un-renormalized GAP of L2-normalized patch tokens (calibrated det cosine)."""
    all_sinks = sink_mask.all(dim=-1, keepdim=True)
    eff_sink = sink_mask & (~all_sinks)
    det_norm = F.normalize(det_tokens_bnd, dim=-1)
    det_clean = torch.where(eff_sink.unsqueeze(-1), torch.zeros_like(det_norm), det_norm)
    valid_cnt = (~eff_sink).to(dtype=det_norm.dtype).sum(dim=1, keepdim=True).clamp_min(1.0)
    return det_clean.sum(dim=1) / valid_cnt


def compute_centered_gem_beta(
    raw_beta: torch.Tensor,
    *,
    beta_max: float = 0.12,
    beta_shift: float = 1.0,
) -> torch.Tensor:
    """Map unconstrained raw_beta to bounded (0, beta_max) matching Centered-GeM focal calibration."""
    return float(beta_max) * torch.sigmoid(raw_beta.float() - float(beta_shift))


def dustbin_cleaned_dual_gem_det_logits(
    det_tokens_bnd: torch.Tensor,
    stage_text: torch.Tensor,
    sink_mask: torch.Tensor,
    w_dust: torch.Tensor | None,
    det_logit_scale: float,
    raw_p: torch.Tensor,
    raw_beta: torch.Tensor,
    grid_side: int = 37,
    *,
    unit_axis: bool = False,
    ortho_diff: bool = False,
    t0_bar: torch.Tensor | None = None,
    unit_axis_eps_delta: float = 0.0,
    logit_scale_t: torch.Tensor | None = None,
    logit_bias_t: torch.Tensor | None = None,
    gem_beta_max: float = 0.12,
    gem_beta_shift: float = 1.0,
    seg_logits_bn2: torch.Tensor | None = None,
    seg_attn_tau: float = 0.0,
    det_gem_on_seg: bool = False,
    det_threshold_centered: bool = False,
    return_patch_margin: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute Dustbin-cleaned (optional Seg-salient) GAP + FP32 Centered-GeM det logits."""
    bsz, n_tokens, _ = det_tokens_bnd.shape
    with torch.amp.autocast(device_type=det_tokens_bnd.device.type, enabled=False):
        det_norm = F.normalize(det_tokens_bnd.float(), dim=-1)
        text_f = stage_text.float()
        all_sinks = sink_mask.all(dim=-1, keepdim=True)
        eff_sink = sink_mask & (~all_sinks)

        if w_dust is not None:
            w_raw = (1.0 - w_dust.float()).clamp(0.0, 1.0)
            w_valid = torch.where(eff_sink, torch.zeros_like(w_raw), w_raw)
        else:
            w_valid = (~eff_sink).float()
        zero_sum = w_valid.sum(dim=1, keepdim=True) <= 1e-6
        w_valid = torch.where(zero_sum, (~eff_sink).float(), w_valid)
        w_tilde = w_valid / w_valid.sum(dim=1, keepdim=True).clamp_min(1e-6)  # [B, N]

        seg_margin_det: torch.Tensor | None = None
        if seg_logits_bn2 is not None:
            seg_l = seg_logits_bn2.detach().float()
            seg_margin_det = (seg_l[..., 1] - seg_l[..., 0]).clamp(-15.0, 15.0)
        if seg_margin_det is not None and float(seg_attn_tau) > 0.0:
            w_attn = torch.softmax((seg_margin_det / float(seg_attn_tau)).masked_fill(eff_sink, -1e9), dim=1)
            w_pool = torch.where(eff_sink, torch.zeros_like(w_tilde), 0.75 * w_tilde + 0.25 * w_attn)
            w_pool = w_pool / w_pool.sum(dim=1, keepdim=True).clamp_min(1e-6)
        else:
            w_pool = w_tilde

        det_pooled = (det_norm * w_pool.unsqueeze(-1)).sum(dim=1)  # [B, 768]
        if unit_axis:
            diff = text_f[..., 1] - text_f[..., 0]
            if ortho_diff and t0_bar is not None:
                tb = t0_bar.float()
                diff = diff - (diff * tb).sum(dim=-1, keepdim=True) * tb
            delta_val = float(unit_axis_eps_delta)
            if delta_val > 0.0:
                d_hat = diff / torch.sqrt(diff.square().sum(dim=-1, keepdim=True) + delta_val * delta_val)
            else:
                d_hat = F.normalize(diff, dim=-1, eps=1e-6)
            u_bar = torch.einsum("bd,bd->b", det_pooled, d_hat)
            s_det = logit_scale_t.float() if logit_scale_t is not None else float(det_logit_scale)
            b_det = logit_bias_t.float() if logit_bias_t is not None else 0.0
            gap_margin = s_det * (u_bar - b_det) if det_threshold_centered else (s_det * u_bar - b_det)
            m = torch.einsum("bnd,bd->bn", det_norm, d_hat)
            gap_logits = None
            denom_floor = 5e-3
        else:
            gap_logits = torch.matmul(float(det_logit_scale) * det_pooled.unsqueeze(1), text_f).squeeze(1)  # [B, 2]
            patch_det = torch.matmul(float(det_logit_scale) * det_norm, text_f)  # [B, N, 2]
            m = patch_det[..., 1] - patch_det[..., 0]
            gap_margin = None
            denom_floor = 1e-3
        m_gem_in = seg_margin_det if (det_gem_on_seg and seg_margin_det is not None) else m
        side = int(grid_side)
        if side * side == n_tokens and side >= 3:
            w_2d = (~eff_sink).float().view(bsz, 1, side, side)
            m_2d = m_gem_in.view(bsz, 1, side, side) * w_2d
            k3 = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=det_tokens_bnd.device)
            cnt = F.conv2d(w_2d, k3, padding=1).clamp_min(1.0)
            m_avg3 = (F.conv2d(m_2d, k3, padding=1) / cnt).view(bsz, n_tokens)
            m_loc = torch.where(eff_sink, m_gem_in, 0.75 * m_gem_in + 0.25 * m_avg3)
        else:
            m_loc = m_gem_in

        m_base = (m_loc * w_tilde).sum(dim=1, keepdim=True)
        m_masked = m_loc.detach().masked_fill(eff_sink, float("nan"))
        med_b = torch.nanmedian(m_masked, dim=1, keepdim=True).values
        med_b = torch.where(torch.isfinite(med_b), med_b, torch.zeros_like(med_b))
        mad_m = torch.nanmedian((m_masked - med_b).abs(), dim=1, keepdim=True).values * 1.4826
        mad_m = torch.where(torch.isfinite(mad_m), mad_m, torch.zeros_like(mad_m))
        m_std = (
            ((m_loc.detach() - m_base.detach()).square() * w_tilde)
            .sum(dim=1, keepdim=True)
            .clamp_min(1e-8)
            .sqrt()
        )
        denom = torch.maximum(mad_m, 0.25 * m_std).clamp_min(denom_floor)
        z_m = ((m_loc - m_base) / denom).clamp(-6.0, 8.0)
        e = F.softplus(z_m - 2.0) + 1e-4  # strictly positive & bounded in FP32
        p_val = 1.5 + 3.0 * torch.sigmoid(raw_p.float())
        gem_val = (w_tilde * e.pow(p_val)).sum(dim=1).clamp_min(1e-12).pow(1.0 / p_val)
        mean_val = (w_tilde * e).sum(dim=1)
        delta_gem = (gem_val - mean_val).clamp_min(0.0)
        beta = compute_centered_gem_beta(raw_beta, beta_max=gem_beta_max, beta_shift=gem_beta_shift)
        if unit_axis:
            total_margin = gap_margin + beta * delta_gem
            out_logits = torch.stack([-0.5 * total_margin, 0.5 * total_margin], dim=-1)
        else:
            gem_shift = torch.stack([-0.5 * beta * delta_gem, 0.5 * beta * delta_gem], dim=-1)
            out_logits = gap_logits + gem_shift
        if return_patch_margin:
            return out_logits, m
        return out_logits


class ScaleAdaptiveDualKernelDecoder(nn.Module):
    """Domain-tag-free 3x3+7x7 stationary multi-scale (and log-SNR adaptive) decoder."""

    VALID_MODES = ("stationary_multiscale", "adaptive", "fixed_3x3", "fixed_5x5", "fixed_7x7", "fixed_9x9", "no_blur")

    def __init__(
        self,
        fine_kernel: int = 3,
        fine_sigma: float = 0.6,
        mid_kernel: int = 7,
        mid_sigma: float = 1.0,
        coarse_kernel: int = 9,
        coarse_sigma: float = 1.35,
        a_ref: float = 0.03,
        decoder_mode: str = "stationary_multiscale",
        blur_in_train: bool = False,
        bounded_gates: bool = True,
        prob_space_smoothing: bool = False,
        train_blur_fine_only: bool = False,
    ):
        super().__init__()
        if decoder_mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported decoder_mode={decoder_mode!r}; expected one of {self.VALID_MODES}")
        self.fine_kernel = int(fine_kernel)
        self.fine_sigma = float(fine_sigma)
        self.mid_kernel = int(mid_kernel)
        self.mid_sigma = float(mid_sigma)
        self.coarse_kernel = int(coarse_kernel)
        self.coarse_sigma = float(coarse_sigma)
        self.a_ref = float(a_ref)
        self.decoder_mode = str(decoder_mode)
        self.blur_in_train = bool(blur_in_train)
        self.bounded_gates = bool(bounded_gates)
        self.prob_space_smoothing = bool(prob_space_smoothing)
        self.train_blur_fine_only = bool(train_blur_fine_only)
        # Dual-gate learnable params (active only when decoder_mode == "adaptive")
        self.gate_raw_scale = nn.Parameter(torch.tensor(1.0))
        self.gate_bias = nn.Parameter(torch.tensor(0.0))
        self.conf_raw_scale = nn.Parameter(torch.tensor(5.5))
        self.conf_bias = nn.Parameter(torch.tensor(0.0))
        if self.decoder_mode != "adaptive":
            for p in (self.gate_raw_scale, self.gate_bias, self.conf_raw_scale, self.conf_bias):
                p.requires_grad_(False)

    @property
    def gate_scale(self) -> torch.Tensor:
        return F.softplus(self.gate_raw_scale)

    def _compute_area_and_conf(self, mean_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        margin = (mean_logits[:, 1] - mean_logits[:, 0]).float()  # [B, H, W]
        m_loc = 0.5 * margin + 0.5 * F.avg_pool2d(
            margin.unsqueeze(1), kernel_size=3, stride=1, padding=1, count_include_pad=False
        ).squeeze(1)
        flat = m_loc.flatten(1)
        med = flat.median(dim=1).values
        mad = (flat - med.unsqueeze(1)).abs().median(dim=1).values * 1.4826
        thresh = (med + 2.5 * mad).view(-1, 1, 1)
        q = F.relu(m_loc - thresh)
        n_cells = float(margin.shape[-2] * margin.shape[-1])
        q_sum = q.sum(dim=(-2, -1))
        q_sq_sum = q.pow(2).sum(dim=(-2, -1)).clamp_min(1e-12)
        has_pos = q.amax(dim=(-2, -1)) > 1e-7
        a_hat = torch.where(has_pos, q_sum.pow(2) / (n_cells * q_sq_sum), torch.full_like(q_sum, 0.50))

        ref_logit = math.log(self.a_ref / (1.0 - self.a_ref))
        z_area = (torch.logit(a_hat.clamp(1e-4, 1.0 - 1e-4)) - ref_logit).clamp(-8.0, 8.0).detach()
        peak_delta = (m_loc.amax(dim=(-2, -1)) - med).clamp_min(0.0)
        denom = torch.maximum(mad, 0.05 * peak_delta + 1e-6)
        snr_peak = (peak_delta / denom).clamp(1.0, 25.0).detach()

        if self.bounded_gates:
            scale = F.softplus(self.gate_raw_scale.float()).clamp(min=0.5, max=3.0)
            g_bias = 0.5 * torch.tanh(self.gate_bias.float())
            w_area = torch.sigmoid(-scale * z_area + g_bias).view(-1, 1, 1, 1)
            z_snr = torch.log(snr_peak / 7.5)
            conf_scale = F.softplus(self.conf_raw_scale.float()).clamp(min=1.0, max=8.0)
            c_bias = 0.5 * torch.tanh(self.conf_bias.float())
            g_conf = torch.sigmoid(conf_scale * z_snr + c_bias).view(-1, 1, 1, 1)
        else:
            scale = F.softplus(self.gate_raw_scale.float())
            w_area = torch.sigmoid(-scale * z_area + self.gate_bias.float()).view(-1, 1, 1, 1)
            z_snr = torch.log(snr_peak / 6.0)
            conf_scale = F.softplus(self.conf_raw_scale.float())
            g_conf = torch.sigmoid(conf_scale * z_snr + self.conf_bias.float()).view(-1, 1, 1, 1)

        coarse_ref = math.log(0.10 / 0.90)
        z_coarse = (torch.logit(a_hat.clamp(1e-4, 1.0 - 1e-4)) - coarse_ref).clamp(-8.0, 8.0).detach().view(-1, 1, 1, 1)
        w_fine = (w_area * g_conf).to(dtype=mean_logits.dtype)
        w_coarse = ((1.0 - w_fine.float()) * torch.sigmoid(z_coarse)).to(dtype=mean_logits.dtype)
        return w_fine, w_coarse, a_hat

    def compute_w_fine(self, mean_logits: torch.Tensor) -> torch.Tensor:
        """Compute scale-invariant dual-gated w_fine = w_area * g_conf in (0, 1)."""
        w_fine, _, _ = self._compute_area_and_conf(mean_logits)
        return w_fine

    def _smooth_tensor(self, feat: torch.Tensor, mean_logits_for_gate: torch.Tensor) -> torch.Tensor:
        if self.decoder_mode == "stationary_multiscale":
            return (
                0.35 * gaussian_blur2d(feat, self.fine_kernel, self.fine_sigma)
                + 0.65 * gaussian_blur2d(feat, self.mid_kernel, self.mid_sigma)
            )
        if self.decoder_mode == "adaptive":
            fine = gaussian_blur2d(feat, self.fine_kernel, self.fine_sigma)
            mid = gaussian_blur2d(feat, self.mid_kernel, self.mid_sigma)
            coarse = gaussian_blur2d(feat, self.coarse_kernel, self.coarse_sigma)
            w_fine, w_coarse, _ = self._compute_area_and_conf(mean_logits_for_gate)
            w_mid = (1.0 - w_fine - w_coarse).clamp_min(0.0)
            return w_fine * fine + w_mid * mid + w_coarse * coarse
        if self.decoder_mode == "fixed_3x3":
            return gaussian_blur2d(feat, 3, 0.6)
        if self.decoder_mode == "fixed_5x5":
            return gaussian_blur2d(feat, 5, 1.0)
        if self.decoder_mode == "fixed_7x7":
            return gaussian_blur2d(feat, 7, 1.0)
        if self.decoder_mode == "fixed_9x9":
            return gaussian_blur2d(feat, 9, 1.5)
        return feat

    def forward(
        self,
        stage_logits: list[torch.Tensor],
        img_size: int = 518,
        test_mode: bool = False,
        return_probs: bool | None = None,
        domain: str = "Industrial",
    ) -> torch.Tensor:
        """Fuse [B, 2, H, W] logits across stages using domain-tag-free 3-kernel continuous mixture (FP32)."""
        _ = domain
        with torch.amp.autocast(device_type=stage_logits[0].device.type, enabled=False):
            mean_logits = torch.stack([s.float() for s in stage_logits], dim=0).mean(dim=0)  # [B, 2, H, W]
            if not test_mode and not self.blur_in_train:
                upsampled = F.interpolate(mean_logits, size=int(img_size), mode="bilinear", align_corners=True)
                probs = F.softmax(upsampled.float(), dim=1)
            elif not test_mode and self.train_blur_fine_only and self.decoder_mode != "adaptive":
                if self.prob_space_smoothing:
                    probs_37 = F.softmax(mean_logits.float(), dim=1)
                    smoothed_p = gaussian_blur2d(probs_37, self.fine_kernel, self.fine_sigma)
                    probs = F.interpolate(
                        smoothed_p, size=int(img_size), mode="bilinear", align_corners=True
                    ).clamp(0.0, 1.0)
                else:
                    smoothed = gaussian_blur2d(mean_logits, self.fine_kernel, self.fine_sigma)
                    upsampled = F.interpolate(smoothed, size=int(img_size), mode="bilinear", align_corners=True)
                    probs = F.softmax(upsampled.float(), dim=1)
            elif self.prob_space_smoothing:
                probs_37 = F.softmax(mean_logits.float(), dim=1)
                smoothed_p = self._smooth_tensor(probs_37, mean_logits)
                probs = F.interpolate(
                    smoothed_p, size=int(img_size), mode="bilinear", align_corners=True
                ).clamp(0.0, 1.0)
            else:
                smoothed = self._smooth_tensor(mean_logits, mean_logits)
                upsampled = F.interpolate(smoothed, size=int(img_size), mode="bilinear", align_corners=True)
                probs = F.softmax(upsampled.float(), dim=1)
            want_single_map = test_mode if return_probs is None else (not bool(return_probs))
            if want_single_map:
                return probs[:, 1, :, :]
            return probs


CalibratedDualKernelDecoderV7 = ScaleAdaptiveDualKernelDecoder
