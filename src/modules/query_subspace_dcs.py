"""Module Group A (M1c): Query-Subspace DCS (d_s=64) & Compact Q/K Attention Gateway (d_a=128)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sink_safe_pruning import inpaint_sink_tokens_3x3


class FourDirectionCumulativeScan(nn.Module):
    """Lightweight 4-direction cumulative average scan operating in compact query subspace d_s=64."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = int(dim)
        self.direction_logits = nn.Parameter(torch.zeros(4))
        self.out_proj = nn.Linear(self.dim, self.dim)

    @staticmethod
    def _cum_avg(x: torch.Tensor, dim: int) -> torch.Tensor:
        x_f = x.float()
        steps = torch.arange(1, x_f.shape[dim] + 1, device=x_f.device, dtype=torch.float32)
        view_shape = [1] * x_f.ndim
        view_shape[dim] = x_f.shape[dim]
        return (x_f.cumsum(dim=dim) / steps.view(*view_shape)).to(dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, W, d_s]
        lr = self._cum_avg(x, dim=2)
        rl = torch.flip(self._cum_avg(torch.flip(x, dims=[2]), dim=2), dims=[2])
        tb = self._cum_avg(x, dim=1)
        bt = torch.flip(self._cum_avg(torch.flip(x, dims=[1]), dim=1), dims=[1])
        w = F.softmax(self.direction_logits, dim=0).to(dtype=x.dtype)
        scanned = w[0] * lr + w[1] * rl + w[2] * tb + w[3] * bt
        return self.out_proj(scanned)


class QuerySubspaceDCS(nn.Module):
    """Directional Cumulative Scan inside compact query space via low-rank bottleneck."""

    def __init__(self, attn_dim: int = 128, scan_dim: int = 64):
        super().__init__()
        self.attn_dim = int(attn_dim)
        self.scan_dim = int(scan_dim)
        self.pre_norm = nn.LayerNorm(self.attn_dim)
        self.down_proj = nn.Linear(self.attn_dim, self.scan_dim)
        self.act = nn.SiLU()
        self.scan = FourDirectionCumulativeScan(self.scan_dim)
        self.up_proj = nn.Linear(self.scan_dim, self.attn_dim)
        self.post_norm = nn.LayerNorm(self.attn_dim)

    def forward(
        self,
        q_patch: torch.Tensor,
        spatial_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """q_patch: [B, N, d_a] -> spatial DCS summary [B, d_a] in FP32."""
        bsz, n_tokens, dim = q_patch.shape
        side = int(math.isqrt(n_tokens))
        if side * side != n_tokens:
            raise ValueError(f"Expected square patch grid in QuerySubspaceDCS, got {n_tokens}")
        with torch.amp.autocast(device_type=q_patch.device.type, enabled=False):
            h = self.pre_norm(q_patch.float()).view(bsz, side, side, dim)
            h = self.act(self.down_proj(h))
            h = self.act(self.scan(h))
            h = self.post_norm(self.up_proj(h))
            if spatial_weights is not None:
                w = spatial_weights.float().clamp_min(0.0).view(bsz, side, side, 1)
                denom = w.sum(dim=(1, 2)).clamp_min(1.0)
                mean_h = (h * w).sum(dim=(1, 2)) / denom
                var_h = ((h - mean_h.view(bsz, 1, 1, dim)).square() * w).sum(dim=(1, 2)) / denom
            else:
                mean_h = h.mean(dim=(1, 2))
                var_h = (h - mean_h.view(bsz, 1, 1, dim)).square().mean(dim=(1, 2))
            return mean_h + 0.5 * torch.sqrt(var_h + 1e-6)


class FactorizedKeyProj(nn.Module):
    """Low-rank factorized text key projection (768 -> r_k -> d_a) with exact eval folding."""

    def __init__(self, text_dim: int = 768, attn_dim: int = 128, rank: int = 64):
        super().__init__()
        self.text_dim = int(text_dim)
        self.attn_dim = int(attn_dim)
        self.rank = int(rank)
        self.k_down = nn.Linear(self.text_dim, self.rank, bias=False)
        self.k_up = nn.Linear(self.rank, self.attn_dim, bias=False)
        self._folded_weight: torch.Tensor | None = None
        self._folded_bias: torch.Tensor | None = None
        self.init_weights()
        self.register_load_state_dict_post_hook(self._post_load_state_dict_hook)

    @staticmethod
    def _post_load_state_dict_hook(module: "FactorizedKeyProj", incompatible_keys) -> None:
        module.clear_folded()
        if not module.training:
            module.fold_weights()

    def init_weights(self) -> None:
        nn.init.xavier_uniform_(self.k_down.weight)
        nn.init.xavier_uniform_(self.k_up.weight)
        if self.k_up.bias is not None:
            nn.init.zeros_(self.k_up.bias)

    def effective_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        w_eff = self.k_up.weight @ self.k_down.weight  # [attn_dim, text_dim]
        b_eff = self.k_up.bias
        return w_eff, b_eff

    def fold_weights(self) -> None:
        with torch.no_grad():
            w_eff, b_eff = self.effective_weight_bias()
            self._folded_weight = w_eff.detach().clone()
            self._folded_bias = None if b_eff is None else b_eff.detach().clone()

    def clear_folded(self) -> None:
        self._folded_weight = None
        self._folded_bias = None

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.clear_folded()
        else:
            self.fold_weights()
        return self

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if not self.training and self._folded_weight is not None:
            bias = None if self._folded_bias is None else self._folded_bias.to(dtype=t.dtype, device=t.device)
            return F.linear(
                t,
                self._folded_weight.to(dtype=t.dtype, device=t.device),
                bias,
            )
        return self.k_up(self.k_down(t))


class CompactAttentionGateway(nn.Module):
    """Per-stage compact Q/K Dual-Simplex (or Shared-Simplex) attention fusion with QuerySubspaceDCS."""

    def __init__(
        self,
        n_groups: int = 3,
        text_dim: int = 768,
        attn_dim: int = 128,
        scan_dim: int = 64,
        key_rank: int = 64,
        tau: float = 0.50,
        dfg_beta: float = 0.10,
        shared_simplex: bool = True,
        q_bias: bool = False,
        use_cosine_qk: bool = True,
        use_dcs: bool = True,
        center_qk_keys: bool = False,
    ):
        super().__init__()
        self.n_groups = int(n_groups)
        self.attn_dim = int(attn_dim)
        self.tau = float(tau)
        self.use_dcs = bool(use_dcs)
        self.center_qk_keys = bool(center_qk_keys)
        self.dfg_beta = float(dfg_beta) if self.use_dcs else 0.0
        self.shared_simplex = bool(shared_simplex)
        self.q_bias = bool(q_bias)
        self.use_cosine_qk = bool(use_cosine_qk)
        self.scale = (self.attn_dim ** 0.5) * self.tau

        self.vision_text_q = nn.ModuleList([nn.Linear(text_dim, attn_dim, bias=self.q_bias) for _ in range(n_groups)])
        self.vision_text_k = nn.ModuleList([FactorizedKeyProj(text_dim, attn_dim, rank=key_rank) for _ in range(n_groups)])
        if self.use_dcs:
            self.dcs_branches = nn.ModuleList([QuerySubspaceDCS(attn_dim=attn_dim, scan_dim=scan_dim) for _ in range(n_groups)])
            self.dcs_raw_gamma = nn.Parameter(torch.zeros(self.n_groups))
        else:
            self.dcs_branches = None
            self.dcs_raw_gamma = None
        for q_proj in self.vision_text_q:
            nn.init.xavier_uniform_(q_proj.weight)
            if q_proj.bias is not None:
                nn.init.zeros_(q_proj.bias)

    def set_dfg_beta(self, beta: float) -> None:
        if not 0.0 <= float(beta) <= 1.0:
            raise ValueError(f"dfg_beta must be in [0, 1], got {beta}")
        self.dfg_beta = float(beta)

    def forward_stage(
        self,
        stage_idx: int,
        seg_tokens_clean: torch.Tensor,
        text_features: torch.Tensor,
        non_sink_mask: torch.Tensor | None = None,
        spatial_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Fuse multi-stage text prototypes for stage_idx with Shared-Simplex routing.

        Args:
            seg_tokens_clean: [B, N, 768] (after sink inpainting)
            text_features: [B, n_groups, 768, 2]
            non_sink_mask: optional bool [B, N] for sink-excluded GAP + DCS query
            spatial_weights: optional [B, N] weights downweighting dead borders in DCS pooling
        """
        with torch.amp.autocast(device_type=seg_tokens_clean.device.type, enabled=False):
            seg_f = seg_tokens_clean.float()
            q_patch = self.vision_text_q[stage_idx](seg_f)  # [B, N, d_a]
            if non_sink_mask is not None:
                w_ns = non_sink_mask.unsqueeze(-1).float()
                q_clean = torch.where(non_sink_mask.unsqueeze(-1), q_patch, torch.zeros_like(q_patch))
                q_gap = q_clean.sum(dim=1) / w_ns.sum(dim=1).clamp_min(1.0)
                q_for_dcs = inpaint_sink_tokens_3x3(q_patch, ~non_sink_mask, renormalize=False)
            else:
                q_gap = q_patch.mean(dim=1)
                q_for_dcs = q_patch

            t_norm = text_features[..., 0].float()  # [B, G, 768]
            t_anom = text_features[..., 1].float()  # [B, G, 768]
            kn = self.vision_text_k[stage_idx](t_norm).float()  # [B, G, d_a]
            ka = self.vision_text_k[stage_idx](t_anom).float()
            if self.center_qk_keys and self.n_groups > 1:
                kn = kn - kn.mean(dim=1, keepdim=True)
                ka = ka - ka.mean(dim=1, keepdim=True)

            qg = q_gap.float()
            beta = float(self.dfg_beta) if (self.use_dcs and self.dcs_branches is not None) else 0.0
            if self.use_cosine_qk:
                inv_tau = 1.0 / max(float(self.tau), 1e-4)
                qg_u = F.normalize(qg, dim=-1, eps=1e-6)
                kn_u = F.normalize(kn, dim=-1, eps=1e-6)
                ka_u = F.normalize(ka, dim=-1, eps=1e-6)
                w_gap_n = F.softmax(torch.einsum("bd,bgd->bg", qg_u, kn_u) * inv_tau, dim=1)
                w_gap_a = F.softmax(torch.einsum("bd,bgd->bg", qg_u, ka_u) * inv_tau, dim=1)
                if beta == 0.0:
                    w_n = w_gap_n
                    w_a = w_gap_a
                else:
                    w_pool = spatial_weights
                    if w_pool is None and non_sink_mask is not None:
                        w_pool = non_sink_mask.float()
                    q_dcs = self.dcs_branches[stage_idx](q_for_dcs, spatial_weights=w_pool)
                    qd_u = F.normalize(q_dcs.float(), dim=-1, eps=1e-6)
                    gamma_s = 1.0 + 0.2 * torch.tanh(self.dcs_raw_gamma[stage_idx].float())
                    w_dcs_n = F.softmax((torch.einsum("bd,bgd->bg", qd_u, kn_u) * gamma_s) * inv_tau, dim=1)
                    w_dcs_a = F.softmax((torch.einsum("bd,bgd->bg", qd_u, ka_u) * gamma_s) * inv_tau, dim=1)
                    w_n = (1.0 - beta) * w_gap_n + beta * w_dcs_n
                    w_a = (1.0 - beta) * w_gap_a + beta * w_dcs_a
            else:
                w_gap_n = F.softmax(torch.einsum("bd,bgd->bg", qg, kn) / self.scale, dim=1)
                w_gap_a = F.softmax(torch.einsum("bd,bgd->bg", qg, ka) / self.scale, dim=1)
                if beta == 0.0:
                    w_n = w_gap_n
                    w_a = w_gap_a
                else:
                    w_pool = spatial_weights
                    if w_pool is None and non_sink_mask is not None:
                        w_pool = non_sink_mask.float()
                    q_dcs = self.dcs_branches[stage_idx](q_for_dcs, spatial_weights=w_pool)
                    qd_raw = q_dcs.float()
                    qg_norm = qg.norm(dim=-1, keepdim=True).detach().clamp_min(1e-6)
                    qd_unit = qd_raw / qd_raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    gamma_s = 1.0 + 0.2 * torch.tanh(self.dcs_raw_gamma[stage_idx].float())
                    qd = qd_unit * qg_norm * gamma_s
                    w_dcs_n = F.softmax(torch.einsum("bd,bgd->bg", qd, kn) / self.scale, dim=1)
                    w_dcs_a = F.softmax(torch.einsum("bd,bgd->bg", qd, ka) / self.scale, dim=1)
                    w_n = (1.0 - beta) * w_gap_n + beta * w_dcs_n
                    w_a = (1.0 - beta) * w_gap_a + beta * w_dcs_a

            w_stage_f = 0.5 * (w_n + w_a)
            if self.shared_simplex:
                w_use_n = w_stage_f
                w_use_a = w_stage_f
            else:
                w_use_n = w_n.float()
                w_use_a = w_a.float()
            fused_n = F.normalize(torch.einsum("bg,bgd->bd", w_use_n, t_norm), dim=-1).to(dtype=text_features.dtype)
            fused_a = F.normalize(torch.einsum("bg,bgd->bd", w_use_a, t_anom), dim=-1).to(dtype=text_features.dtype)

        fused = torch.stack([fused_n, fused_a], dim=-1)  # [B, 768, 2]
        stats = {
            "w_stage": w_stage_f.detach(),
            "w_stage_grad": w_stage_f,
            "w_normal": w_use_n.detach(),
            "w_abnormal": w_use_a.detach(),
            "w_normal_raw": w_n.detach(),
            "w_abnormal_raw": w_a.detach(),
        }
        return fused, stats
