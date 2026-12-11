"""Module Group B (M2): Lite-ProtoCoPS (~0.04M params, 0 VAE, 0 test-time Text Encoder passes)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_stage1_prototypes(
    seg_tokens_stage0: torch.Tensor,
    base_text_stage0: torch.Tensor,
    sink_mask: torch.Tensor,
    *,
    gamma_entropy: float = 0.0,
    topk_fraction: float = 0.05,
    temp_norm: float = 10.0,
    w_dust: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Extract zero-parameter sink-free & Dustbin-filtered Normal Anchor, Active Anomaly Prototype, and contrast gap.

    Args:
        seg_tokens_stage0: [B, N, D] L2-normalized Stage-1 segmentation tokens (D=768).
        base_text_stage0: [D, 2] or [B, D, 2] frozen Stage-1 CLIP text prototypes (normal, abnormal).
        sink_mask: [B, N] bool tensor where True indicates norm-spike sink tokens (EXCLUDED from prototypes).
        w_dust: optional [B, N] Soft-Routed Dustbin weights in [0, 1] filtering dead outer borders.
    """
    bsz, n_tokens, dim = seg_tokens_stage0.shape
    if base_text_stage0.ndim == 2:
        t0 = base_text_stage0.unsqueeze(0).expand(bsz, -1, -1)
    else:
        t0 = base_text_stage0

    logits = torch.matmul(10.0 * seg_tokens_stage0.float(), t0.float())  # [B, N, 2]
    probs = F.softmax(logits, dim=-1)
    p_anom = probs[..., 1]  # [B, N]
    p_clamped = probs.clamp(min=1e-7, max=1.0 - 1e-7)
    entropy = -(p_clamped * torch.log(p_clamped)).sum(dim=-1) / 0.69314718056  # normalized binary entropy in [0, 1]
    salience = p_anom + float(gamma_entropy) * entropy  # [B, N]

    all_sinks = sink_mask.all(dim=-1, keepdim=True)
    eff_sink = sink_mask & (~all_sinks)
    with torch.amp.autocast(device_type=seg_tokens_stage0.device.type, enabled=False):
        seg_f = seg_tokens_stage0.float()
        clean_tokens = torch.where(eff_sink.unsqueeze(-1), torch.zeros_like(seg_f), seg_f)

        # Normal anchor: Dustbin-filtered softmax over -temp_norm * p_anom on non-sink tokens
        norm_logits = (-float(temp_norm) * p_anom.float()).masked_fill(eff_sink, float("-inf"))
        if w_dust is not None:
            keep_w = (1.0 - w_dust.float()).clamp_min(1e-6)
            norm_logits = norm_logits + torch.log(keep_w)
        w_norm = F.softmax(norm_logits, dim=-1)
        p_normal_proto = F.normalize(torch.einsum("bn,bnd->bd", w_norm, clean_tokens), dim=-1)

        # Active anomaly prototype: top-k non-sink salience patches (capped by valid non-sink count)
        valid_min = max(1, int((~eff_sink).sum(dim=-1).min().item()))
        k_top = max(1, min(int(round(float(topk_fraction) * n_tokens)), valid_min))
        sal_masked = salience.float().masked_fill(eff_sink, float("-inf"))
        top_vals, top_idx = torch.topk(sal_masked, k=k_top, dim=-1)
        top_tokens = torch.gather(
            clean_tokens,
            dim=1,
            index=top_idx.unsqueeze(-1).expand(-1, -1, dim),
        )
        w_anom = F.softmax(float(temp_norm) * top_vals, dim=-1)
        p_anom_proto = F.normalize(torch.einsum("bk,bkd->bd", w_anom, top_tokens), dim=-1)

    # Confidence scalar (softmax-peak weighted to avoid top-68 dilution on <1% micro-lesions)
    top_risk = torch.gather(p_anom.masked_fill(eff_sink, 0.0), dim=1, index=top_idx)
    anom_confidence = (w_anom.float() * top_risk.float()).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)  # [B, 1]
    d_axis = F.normalize(t0.float()[..., 1] - t0.float()[..., 0], dim=-1)  # [B, D]
    contrast_gap = (
        (p_anom_proto.float() - p_normal_proto.float()) * d_axis
    ).sum(dim=-1, keepdim=True)  # [B, 1]

    return {
        "logits_stage0": logits,
        "risk": p_anom,
        "entropy": entropy,
        "salience": salience,
        "normal_proto": p_normal_proto,
        "abnormal_proto": p_anom_proto,
        "anom_confidence": anom_confidence,
        "contrast_gap": contrast_gap,
    }


class LiteProtoCoPS(nn.Module):
    """Lightweight post-encoder conditional prototype synthesizer (~39.5k params, 0 Text Encoder passes).

    Maintains a cached frozen CLIP class prototype tensor T_0 [G, 768, 2] per class and synthesizes
    per-image post-encoder residual Delta_T(I) directly in 768-dim space from Stage-1 sink-free prototypes.
    """

    def __init__(
        self,
        text_dim: int = 768,
        n_groups: int = 3,
        proto_dim: int = 24,
        boq_num_queries: int = 0,
        boq_dim: int = 8,
        norm_delta_cap: float = 0.08,
        anom_delta_cap: float = 0.25,
    ):
        super().__init__()
        self.text_dim = int(text_dim)
        self.n_groups = int(n_groups)
        self.proto_dim = int(proto_dim)
        self.boq_num_queries = int(boq_num_queries)
        self.boq_dim = int(boq_dim)
        self.norm_delta_cap = float(norm_delta_cap)
        self.anom_delta_cap = float(anom_delta_cap)

        self.proj_norm = nn.Linear(self.text_dim, self.proto_dim)
        self.proj_anom = nn.Linear(self.text_dim, self.proto_dim)
        self.proj_contrast = nn.Linear(self.text_dim, self.proto_dim, bias=False)
        if self.boq_num_queries > 0:
            self.boq_queries = nn.Parameter(torch.empty(self.boq_num_queries, self.boq_dim))
            self.boq_k_proj = nn.Linear(self.text_dim, self.boq_dim, bias=False)
            self.boq_v_proj = nn.Linear(self.text_dim, self.boq_dim, bias=False)
            self.boq_fuse = nn.Linear(self.boq_num_queries * self.boq_dim, 2 * self.proto_dim, bias=False)
        self.group_embed = nn.Parameter(torch.zeros(self.n_groups, self.proto_dim))
        self.state_embed = nn.Parameter(torch.zeros(2, self.proto_dim))
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(self.proto_dim, self.text_dim, bias=False)

        # In-memory cache of frozen CLIP text prototypes T_0 keyed by (dataset_name, class_name)
        self._cached_t0: dict[tuple[str, str], torch.Tensor] = {}
        self.alpha_current: float = 0.20
        self.init_weights()

    def init_weights(self) -> None:
        nn.init.xavier_uniform_(self.proj_norm.weight)
        nn.init.zeros_(self.proj_norm.bias)
        nn.init.xavier_uniform_(self.proj_anom.weight)
        nn.init.zeros_(self.proj_anom.bias)
        nn.init.xavier_uniform_(self.proj_contrast.weight)
        if self.boq_num_queries > 0:
            nn.init.normal_(self.boq_queries, mean=0.0, std=0.02)
            nn.init.xavier_uniform_(self.boq_k_proj.weight)
            nn.init.xavier_uniform_(self.boq_v_proj.weight)
            nn.init.xavier_uniform_(self.boq_fuse.weight)
        nn.init.normal_(self.group_embed, mean=0.0, std=0.02)
        nn.init.normal_(self.state_embed, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.weight)

    def set_alpha(self, alpha: float) -> None:
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(f"alpha_current must be in [0, 1], got {alpha}")
        self.alpha_current = float(alpha)

    def register_cached_t0(self, key: tuple[str, str], t0: torch.Tensor) -> None:
        """Cache frozen CLIP text embedding T_0 [n_groups, 768, 2]."""
        self._cached_t0[key] = t0.detach().clone()

    def get_cached_t0(self, key: tuple[str, str], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if key not in self._cached_t0:
            raise KeyError(f"T_0 cache miss for {key}; pre-cache T_0 once per class before forward.")
        return self._cached_t0[key].to(device=device, dtype=dtype)

    def has_cached_t0(self, key: tuple[str, str]) -> bool:
        return key in self._cached_t0

    def forward(
        self,
        t0: torch.Tensor,
        normal_proto: torch.Tensor,
        abnormal_proto: torch.Tensor,
        anom_confidence: torch.Tensor,
        *,
        contrast_gap: torch.Tensor | None = None,
        patch_tokens: torch.Tensor | None = None,
        sink_mask: torch.Tensor | None = None,
        shuffle_delta: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Synthesize per-image conditioned prototypes T(I) in FP32 with origin-safe C-inf norm caps."""
        bsz = normal_proto.shape[0]
        if t0.ndim == 3:
            t0_b = t0.unsqueeze(0).expand(bsz, -1, -1, -1)  # [B, G, D, 2]
        else:
            t0_b = t0

        def _lin32(layer: nn.Linear, inp: torch.Tensor) -> torch.Tensor:
            bias = layer.bias.float() if layer.bias is not None else None
            return F.linear(inp, layer.weight.float(), bias)

        with torch.amp.autocast(device_type=normal_proto.device.type, enabled=False):
            n_f = normal_proto.float()
            a_f = abnormal_proto.float()
            conf_f = anom_confidence.float()
            diff = a_f - n_f
            h_n = _lin32(self.proj_norm, n_f)  # [B, p]
            h_a = _lin32(self.proj_anom, a_f) + conf_f * _lin32(self.proj_contrast, diff)

            if patch_tokens is not None and self.boq_num_queries > 0:
                p_f = patch_tokens.float()
                if sink_mask is not None:
                    all_masked = sink_mask.all(dim=-1, keepdim=True)
                    eff_mask = sink_mask & (~all_masked)
                    clean_patches = torch.where(eff_mask.unsqueeze(-1), torch.zeros_like(p_f), p_f)
                else:
                    eff_mask = None
                    clean_patches = p_f
                q = self.boq_queries.float().unsqueeze(0).expand(bsz, -1, -1)  # [B, M, d_q]
                k = _lin32(self.boq_k_proj, clean_patches)  # [B, N, d_q]
                v = _lin32(self.boq_v_proj, clean_patches)  # [B, N, d_q]
                scale = float(self.boq_dim) ** -0.5
                attn_logits = torch.matmul(q, k.transpose(-2, -1)) * scale
                if eff_mask is not None:
                    attn_logits = attn_logits.masked_fill(eff_mask.unsqueeze(1), float("-inf"))
                attn_w = F.softmax(attn_logits, dim=-1)
                boq_out = torch.matmul(attn_w, v)  # [B, M, d_q]
                boq_flat = F.normalize(boq_out, dim=-1, eps=1e-6).reshape(bsz, self.boq_num_queries * self.boq_dim)
                h_ctx_n, h_ctx_a = _lin32(self.boq_fuse, boq_flat).chunk(2, dim=-1)
                h_n = h_n + h_ctx_n
                h_a = h_a + h_ctx_a

            h_states = torch.stack([h_n, h_a], dim=1)  # [B, 2, p]
            h_grid = (
                h_states.unsqueeze(1)
                + self.group_embed.float().unsqueeze(0).unsqueeze(2)
                + self.state_embed.float().unsqueeze(0).unsqueeze(1)
            )  # [B, G, 2, p]
            delta = _lin32(self.out_proj, self.act(h_grid))  # [B, G, 2, 768]

            if contrast_gap is not None:
                c_abs = ((conf_f - 0.65) / 0.25).clamp(0.0, 1.0)
                c_gap = ((contrast_gap.float() - 0.15) / 0.20).clamp(0.0, 1.0)
                c_anom = c_abs * c_gap
            else:
                c_anom = ((conf_f - 0.50) / 0.30).clamp(0.0, 1.0)

            if shuffle_delta and bsz > 1:
                delta = torch.roll(delta, shifts=1, dims=0)
                c_anom = torch.roll(c_anom, shifts=1, dims=0)

            def _cap_norm(v: torch.Tensor, max_n: float) -> torch.Tensor:
                v_f = v.float()
                m = float(max_n)
                # Origin-safe C-inf norm cap: y(0)=0, dy/dv|_0 = I (fixes zero-Jacobian saddle trap)
                r = torch.sqrt(v_f.square().sum(dim=-1, keepdim=True) + 1e-12)
                scale = (m * torch.tanh(r / m)) / r
                return v_f * scale

            delta_norm = _cap_norm(delta[:, :, 0, :], self.norm_delta_cap)
            delta_anom = _cap_norm(delta[:, :, 1, :], self.anom_delta_cap) * c_anom.view(bsz, 1, 1)
            delta = torch.stack([delta_norm, delta_anom], dim=2).permute(1, 0, 3, 2).contiguous()  # [G, B, 768, 2]

            t0_g = t0_b.float().permute(1, 0, 2, 3).contiguous()  # [G, B, 768, 2]
            synth = F.normalize(t0_g + delta, dim=2)
            alpha = float(self.alpha_current)
            main_text = F.normalize((1.0 - alpha) * t0_g + alpha * synth, dim=2)
        return main_text.to(dtype=t0.dtype), synth.to(dtype=t0.dtype)

    @staticmethod
    def compute_dual_space_regularization(
        t0: torch.Tensor,
        synth_text: torch.Tensor,
        main_text: torch.Tensor,
        key_projections: nn.ModuleList | None = None,
        *,
        t0_aligned: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute L_kg (768-dim cosine anchor) and L_k (detached W_K key-space anchor) wrt frozen t0_raw."""
        if t0.ndim == 3:
            t0_g = t0.unsqueeze(1).expand_as(synth_text).detach()
        else:
            t0_g = t0.permute(1, 0, 2, 3).detach()

        with torch.amp.autocast(device_type=synth_text.device.type, enabled=False):
            synth_f = synth_text.float()
            main_f = main_text.float()
            t0_f = t0_g.float()
            l_kg = (1.0 - F.cosine_similarity(synth_f, t0_f, dim=2)).mean()
            if t0_aligned is not None:
                ta_g = (
                    t0_aligned.unsqueeze(1).expand_as(synth_text).float()
                    if t0_aligned.ndim == 3
                    else t0_aligned.permute(1, 0, 2, 3).float()
                )
                l_kg = 0.5 * l_kg + 0.5 * (1.0 - F.cosine_similarity(ta_g, t0_f, dim=2)).mean()

            if key_projections is None:
                return l_kg, torch.zeros((), device=synth_text.device, dtype=torch.float32)

            k_losses = []
            # Compare main_text (and optional aligned t0) vs frozen t0_raw in detached W_K key space per stage
            t_main = main_f.permute(1, 0, 3, 2)  # [B, G, 2, 768]
            t_ref = t0_f.permute(1, 0, 3, 2)
            t_al = None
            if t0_aligned is not None:
                t_al = (
                    t0_aligned.unsqueeze(0).expand(t_main.shape[0], -1, -1, -1).permute(0, 1, 3, 2).float()
                    if t0_aligned.ndim == 3
                    else t0_aligned.permute(0, 1, 3, 2).float()
                )
            for k_proj in key_projections:
                if hasattr(k_proj, "effective_weight_bias"):
                    w_eff, b_eff = k_proj.effective_weight_bias()
                    w_det = w_eff.detach().float()
                    b_det = b_eff.detach().float() if b_eff is not None else None
                else:
                    w_det = k_proj.weight.detach().float()
                    b_det = k_proj.bias.detach().float() if k_proj.bias is not None else None
                k_main = F.normalize(F.linear(t_main, w_det, b_det), dim=-1)
                k_ref = F.normalize(F.linear(t_ref, w_det, b_det), dim=-1)
                loss_k_stage = (1.0 - F.cosine_similarity(k_main, k_ref, dim=-1)).mean()
                if t_al is not None:
                    k_al = F.normalize(F.linear(t_al, w_det, b_det), dim=-1)
                    loss_k_stage = 0.5 * loss_k_stage + 0.5 * (1.0 - F.cosine_similarity(k_al, k_ref, dim=-1)).mean()
                k_losses.append(loss_k_stage)

            l_k = torch.stack(k_losses).mean()
            return l_kg, l_k


SafeProtoCoPSV7 = LiteProtoCoPS
