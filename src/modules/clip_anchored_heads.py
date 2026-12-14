"""Module Group A (M1b): CLIP-Anchored Low-Rank Task Heads (Seg & Det, r=32) with eval weight folding."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPAnchoredLowRankHead(nn.Module):
    """Wide CLIP-anchored head (stage_ln + learnable gamma_w0*W_0 + foldable linear r_lin + wide r_nl).

    Eliminates Stage-0 LayerNorm drift amplification and orthogonal W_0 norm dilution via per-stage gamma_w0.
    """

    def __init__(
        self,
        ln_post: nn.Module,
        clip_visual_proj: torch.Tensor,
        rank: int = 32,
        alpha: float = 32.0,
        rank_nl: int = 64,
        alpha_nl: float = 64.0,
        nonlinear: bool = True,
        gamma_w0_init: float = 1.0,
        nl_negative_slope: float = 0.1,
        init_stage_ln_from_clip: bool = True,
        post_ln_mode: bool = True,
        nl_gate_max: float = 0.60,
        nl_gate_init: float = -1.1,
        gamma_w0_min: float = 0.0,
        gamma_w0_max: float | None = None,
        learnable_gamma_w0: bool | None = None,
        smooth_gamma_w0: bool = False,
        nl_act: str = "leaky_relu",
        nl_dropout: float = 0.0,
        adaptive_anchor_release: bool = False,
    ):
        super().__init__()
        self.c_in, self.c_out = int(clip_visual_proj.shape[0]), int(clip_visual_proj.shape[1])
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(max(self.rank, 1))
        self.nonlinear = bool(nonlinear)
        self.rank_nl = int(rank_nl) if self.nonlinear else 0
        self.alpha_nl = float(alpha_nl)
        self.scale_nl = self.alpha_nl / float(max(self.rank_nl, 1)) if self.rank_nl > 0 else 0.0
        self.nl_negative_slope = float(nl_negative_slope)
        self.nl_act = str(nl_act)
        if self.nl_act not in ("leaky_relu", "tanh"):
            raise ValueError(f"Unsupported nl_act={nl_act!r}; expected 'leaky_relu' or 'tanh'")
        self.nl_dropout = float(nl_dropout)
        self.init_stage_ln_from_clip = bool(init_stage_ln_from_clip)
        self.post_ln_mode = bool(post_ln_mode)
        if adaptive_anchor_release and not self.post_ln_mode:
            raise ValueError("Anchor release requires Post-LN")
        # sigmoid(log(5)) = 5/6, so gamma starts at 0.875.
        self.release_logit = nn.Parameter(torch.tensor(math.log(5.), dtype=torch.float32)) if adaptive_anchor_release else None
        self.nl_gate_max = float(nl_gate_max)
        self.gamma_w0_min = float(gamma_w0_min)
        self.gamma_w0_max = None if gamma_w0_max is None else float(gamma_w0_max)
        self.smooth_gamma_w0 = bool(smooth_gamma_w0)

        # Non-trainable initial CLIP references (without "ln_post_" name substring)
        self.register_buffer("_ln_init_w", ln_post.weight.detach().float().clone())
        self.register_buffer("_ln_init_b", ln_post.bias.detach().float().clone())
        self.ln_eps = float(getattr(ln_post, "eps", 1e-5))
        self.register_buffer("base_proj", clip_visual_proj.detach().float().clone())

        self.stage_ln = nn.LayerNorm(self.c_in, eps=self.ln_eps)
        gw0_learnable = (not self.post_ln_mode) if learnable_gamma_w0 is None else bool(learnable_gamma_w0)
        gw0_val = 1.0 if (self.post_ln_mode and learnable_gamma_w0 is None) else float(gamma_w0_init)
        if (
            gw0_learnable
            and self.smooth_gamma_w0
            and self.gamma_w0_max is not None
            and self.gamma_w0_max > self.gamma_w0_min
        ):
            span = float(self.gamma_w0_max - self.gamma_w0_min)
            p = min(max((gw0_val - self.gamma_w0_min) / span, 1e-4), 1.0 - 1e-4)
            self.gamma_w0 = nn.Parameter(torch.tensor(math.log(p / (1.0 - p)), dtype=torch.float32))
        elif gw0_learnable:
            self.gamma_w0 = nn.Parameter(torch.tensor(gw0_val, dtype=torch.float32))
        else:
            self.register_buffer("gamma_w0", torch.tensor(gw0_val, dtype=torch.float32))
        if self.post_ln_mode:
            self.nl_raw_gate = nn.Parameter(torch.tensor(float(nl_gate_init), dtype=torch.float32))
        else:
            self.nl_raw_gate = None
        self.lora_A_lin = nn.Parameter(torch.empty(self.c_in, self.rank))
        self.lora_B_lin = nn.Parameter(torch.empty(self.rank, self.c_out))
        if self.nonlinear and self.rank_nl > 0:
            self.lora_A_nl = nn.Parameter(torch.empty(self.c_in, self.rank_nl))
            self.bias_A_nl = nn.Parameter(torch.zeros(self.rank_nl))
            self.act = nn.Tanh() if self.nl_act == "tanh" else nn.LeakyReLU(self.nl_negative_slope)
            self.lora_B_nl = nn.Parameter(torch.empty(self.rank_nl, self.c_out))
        else:
            self.lora_A_nl = None
            self.bias_A_nl = None
            self.act = None
            self.lora_B_nl = None

        self._folded_proj: torch.Tensor | None = None
        self._folded_B_nl: torch.Tensor | None = None
        self.init_weights()
        self.register_load_state_dict_post_hook(self._post_load_state_dict_hook)

    @property
    def lora_A(self) -> torch.Tensor:
        return self.lora_A_lin

    @property
    def lora_B(self) -> torch.Tensor:
        return self.lora_B_lin

    @staticmethod
    def _post_load_state_dict_hook(module: "CLIPAnchoredLowRankHead", incompatible_keys) -> None:
        module.clear_folded()
        if not module.training:
            module.fold_weights()

    def init_weights(self) -> None:
        with torch.no_grad():
            if self.init_stage_ln_from_clip:
                self.stage_ln.weight.copy_(self._ln_init_w)
                self.stage_ln.bias.copy_(self._ln_init_b)
            else:
                nn.init.ones_(self.stage_ln.weight)
                nn.init.zeros_(self.stage_ln.bias)
        bound = 1.0 / math.sqrt(float(self.c_in))
        nn.init.uniform_(self.lora_A_lin, -bound, bound)
        nn.init.zeros_(self.lora_B_lin)
        if self.lora_A_nl is not None:
            nn.init.uniform_(self.lora_A_nl, -bound, bound)
            nn.init.zeros_(self.bias_A_nl)
            nn.init.zeros_(self.lora_B_nl)

    def effective_gamma_w0(self) -> torch.Tensor:
        if (
            self.smooth_gamma_w0
            and self.gamma_w0_max is not None
            and self.gamma_w0_max > self.gamma_w0_min
            and isinstance(self.gamma_w0, nn.Parameter)
        ):
            return self.gamma_w0_min + (self.gamma_w0_max - self.gamma_w0_min) * torch.sigmoid(self.gamma_w0.float())
        gw0 = self.gamma_w0.float()
        if self.gamma_w0_min > 0.0 or self.gamma_w0_max is not None:
            gw0 = gw0.clamp(
                min=(self.gamma_w0_min if self.gamma_w0_min > 0.0 else None),
                max=self.gamma_w0_max,
            )
        return gw0

    def effective_weight(self) -> torch.Tensor:
        return self.effective_gamma_w0() * self.base_proj.float() + self.scale * (self.lora_A_lin.float() @ self.lora_B_lin.float())

    def fold_weights(self) -> None:
        with torch.no_grad():
            if self.post_ln_mode:
                self._folded_proj = (
                    self.scale * (self.lora_A_lin.detach().float() @ self.lora_B_lin.detach().float())
                ).clone()
            else:
                self._folded_proj = self.effective_weight().detach().clone()
            if self.nonlinear and self.lora_B_nl is not None:
                self._folded_B_nl = (self.lora_B_nl.detach().float() * self.scale_nl).clone()
            else:
                self._folded_B_nl = None

    def clear_folded(self) -> None:
        self._folded_proj = None
        self._folded_B_nl = None

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.clear_folded()
        else:
            self.fold_weights()
        return self

    def release_gamma(self) -> torch.Tensor:
        if self.release_logit is None:
            raise RuntimeError("Anchor release is disabled")
        gamma = 0.25 + 0.75 * self.release_logit.float().sigmoid()
        # Preserve the open interval even when FP32 sigmoid saturates.
        eps = torch.finfo(gamma.dtype).eps
        return gamma.clamp(0.25 + eps, 1.0 - eps)

    def effective_nl_eta(self) -> float | None:
        if not self.post_ln_mode or self.nl_raw_gate is None:
            return None
        return float(self.nl_gate_max * torch.sigmoid(self.nl_raw_gate.detach().float()).item())

    def forward(self, x: torch.Tensor, out_ln: nn.Module | None = None) -> torch.Tensor:
        """Project [B, N, 1024] -> [B, N, 768] via StageLN + foldable W_0/r_lin + Post-LN trust-gated r_nl."""
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            h = F.layer_norm(
                x_f,
                (self.c_in,),
                self.stage_ln.weight.to(device=x.device, dtype=torch.float32),
                self.stage_ln.bias.to(device=x.device, dtype=torch.float32),
                self.ln_eps,
            )
            r_nl: torch.Tensor | None = None
            if self.post_ln_mode:
                base = h @ self.base_proj.to(device=x.device, dtype=torch.float32)
                if out_ln is not None:
                    u_base = F.layer_norm(
                        base,
                        (self.c_out,),
                        out_ln.weight.to(device=x.device, dtype=torch.float32),
                        None if out_ln.bias is None else out_ln.bias.to(device=x.device, dtype=torch.float32),
                        float(getattr(out_ln, "eps", 1e-5)),
                    )
                else:
                    u_base = base
                if not self.training and self._folded_proj is not None:
                    delta_lin = h @ self._folded_proj.to(device=x.device, dtype=torch.float32)
                    if self.nonlinear and self._folded_B_nl is not None:
                        lat = self.act(
                            h @ self.lora_A_nl.to(device=x.device, dtype=torch.float32)
                            + self.bias_A_nl.to(device=x.device, dtype=torch.float32)
                        )
                        r_nl = lat @ self._folded_B_nl.to(device=x.device, dtype=torch.float32)
                else:
                    delta_lin = (
                        (h @ self.lora_A_lin.to(device=x.device, dtype=torch.float32))
                        @ self.lora_B_lin.to(device=x.device, dtype=torch.float32)
                    ) * self.scale
                    if self.nonlinear and self.lora_A_nl is not None:
                        lat = self.act(
                            h @ self.lora_A_nl.to(device=x.device, dtype=torch.float32)
                            + self.bias_A_nl.to(device=x.device, dtype=torch.float32)
                        )
                        if self.training and self.nl_dropout > 0.0:
                            lat = F.dropout(lat, p=self.nl_dropout, training=True)
                        r_nl = (lat @ self.lora_B_nl.to(device=x.device, dtype=torch.float32)) * self.scale_nl
                r_tot = delta_lin + r_nl if r_nl is not None else delta_lin
                if self.nl_raw_gate is not None:
                    r_rms_sq = r_tot.square().mean(dim=-1, keepdim=True)
                    r_bounded = r_tot / torch.sqrt(1.0 + r_rms_sq)
                    eta = self.nl_gate_max * torch.sigmoid(self.nl_raw_gate.float().to(device=x.device))
                    if self.release_logit is not None:
                        u_base = self.release_gamma() * u_base
                    out = u_base + eta * r_bounded
                else:
                    out = u_base + r_tot
            else:
                if not self.training and self._folded_proj is not None:
                    out_lin = h @ self._folded_proj.to(device=x.device, dtype=torch.float32)
                    if self.nonlinear and self._folded_B_nl is not None:
                        lat = self.act(
                            h @ self.lora_A_nl.to(device=x.device, dtype=torch.float32)
                            + self.bias_A_nl.to(device=x.device, dtype=torch.float32)
                        )
                        r_nl = lat @ self._folded_B_nl.to(device=x.device, dtype=torch.float32)
                else:
                    base = (h @ self.base_proj.to(device=x.device, dtype=torch.float32)) * self.effective_gamma_w0().to(device=x.device, dtype=torch.float32)
                    delta_lin = (
                        (h @ self.lora_A_lin.to(device=x.device, dtype=torch.float32))
                        @ self.lora_B_lin.to(device=x.device, dtype=torch.float32)
                    ) * self.scale
                    out_lin = base + delta_lin
                    if self.nonlinear and self.lora_A_nl is not None:
                        lat = self.act(
                            h @ self.lora_A_nl.to(device=x.device, dtype=torch.float32)
                            + self.bias_A_nl.to(device=x.device, dtype=torch.float32)
                        )
                        if self.training and self.nl_dropout > 0.0:
                            lat = F.dropout(lat, p=self.nl_dropout, training=True)
                        r_nl = (lat @ self.lora_B_nl.to(device=x.device, dtype=torch.float32)) * self.scale_nl
                out = out_lin + r_nl if r_nl is not None else out_lin
        return out.to(dtype=orig_dtype)


class StageTextAligner(nn.Module):
    """Per-stage low-rank nonlinear residual aligner on cached frozen CLIP text features T_0.

    Operates strictly on cached [G, 768, 2] frozen EOS prototypes (0 test-time Text Encoder calls,
    and 0 test-time FLOPs when folded into _folded_cache at eval).
    """

    def __init__(self, n_groups: int = 3, text_dim: int = 768, rank: int = 16, scale: float = 1.0, max_delta_norm: float = 0.15):
        super().__init__()
        self.n_groups = int(n_groups)
        self.text_dim = int(text_dim)
        self.rank = int(rank)
        self.scale = float(scale)
        self.max_delta_norm = float(max_delta_norm)

        self.lns = nn.ModuleList([nn.LayerNorm(self.text_dim) for _ in range(self.n_groups)])
        self.lora_As = nn.ParameterList(
            [nn.Parameter(torch.empty(self.text_dim, self.rank)) for _ in range(self.n_groups)]
        )
        self.lora_Bs = nn.ParameterList(
            [nn.Parameter(torch.empty(self.rank, self.text_dim)) for _ in range(self.n_groups)]
        )
        self.act = nn.LeakyReLU(0.1)
        self._folded_cache: dict[tuple[str, str], torch.Tensor] = {}
        self.init_weights()
        self.register_load_state_dict_post_hook(self._post_load_state_dict_hook)

    @staticmethod
    def _post_load_state_dict_hook(module: "StageTextAligner", incompatible_keys) -> None:
        module.clear_folded()

    def init_weights(self) -> None:
        bound = 1.0 / math.sqrt(float(self.text_dim))
        for g in range(self.n_groups):
            nn.init.ones_(self.lns[g].weight)
            nn.init.zeros_(self.lns[g].bias)
            nn.init.uniform_(self.lora_As[g], -bound, bound)
            nn.init.zeros_(self.lora_Bs[g])

    def clear_folded(self) -> None:
        self._folded_cache.clear()

    def train(self, mode: bool = True):
        super().train(mode)
        self.clear_folded()
        return self

    def forward(self, t0_raw: torch.Tensor) -> torch.Tensor:
        """Align cached frozen prototypes [G, D, 2] -> L2-normalized [G, D, 2] in FP32 with norm-safe trust region."""
        orig_dtype = t0_raw.dtype
        norm_div = math.sqrt(float(self.text_dim))
        m_cap = float(self.max_delta_norm)
        with torch.amp.autocast(device_type=t0_raw.device.type, enabled=False):
            aligned_stages = []
            for g in range(self.n_groups):
                v = t0_raw[g].float().transpose(0, 1)  # [2, D]
                v_in = self.lns[g](v) / norm_div
                lat = self.act(v_in @ self.lora_As[g].float())  # [2, r]
                raw_delta = (lat @ self.lora_Bs[g].float()) * self.scale  # [2, D]
                delta = raw_delta / torch.sqrt(1.0 + raw_delta.square().sum(dim=-1, keepdim=True) / (m_cap * m_cap))
                v_out = F.normalize(v + delta, dim=-1).transpose(0, 1)  # [D, 2]
                aligned_stages.append(v_out)
            out = torch.stack(aligned_stages, dim=0)  # [G, D, 2]
        return out.to(dtype=orig_dtype)


class DualCLIPAnchoredTaskHeads(nn.Module):
    """Per-stage decoupled Seg and Det CLIP-anchored wide heads with stage-gated W_0 + LayerNorm(768)."""

    def __init__(
        self,
        ln_post: nn.Module,
        clip_visual_proj: torch.Tensor,
        n_groups: int = 3,
        rank: int = 32,
        alpha: float = 32.0,
        rank_nl: int = 64,
        alpha_nl: float = 64.0,
        nonlinear: bool = True,
        seg_nl_rank: int | None = None,
        seg_nl_alpha: float | None = None,
        det_nl_rank: int | None = None,
        det_nl_alpha: float | None = None,
        gamma_w0_inits: tuple[float, ...] | None = None,
        seg_gamma_w0_inits: tuple[float, ...] | None = None,
        det_gamma_w0_inits: tuple[float, ...] | None = None,
        nl_negative_slope: float = 0.1,
        stage_ln_clip_last_only: bool = False,
        post_ln_mode: bool = False,
        nl_gate_max: float = 0.60,
        nl_gate_init: float = -1.1,
        seg_stage2_post_ln: bool = False,
        adaptive_anchor_release: bool = False,
        seg_gamma_w0_mins: tuple[float, ...] | None = None,
        det_gamma_w0_mins: tuple[float, ...] | None = None,
        seg_gamma_w0_maxs: tuple[float, ...] | None = None,
        det_gamma_w0_maxs: tuple[float, ...] | None = None,
        smooth_gamma_w0: bool = False,
        seg_nl_act: str = "leaky_relu",
        det_nl_act: str = "leaky_relu",
        head_nl_dropout: float = 0.0,
        zero_head_ln_bias: bool = False,
    ):
        super().__init__()
        c_out = int(clip_visual_proj.shape[1])
        eff_seg_nl_r = int(rank_nl if seg_nl_rank is None else seg_nl_rank)
        eff_seg_nl_a = float(alpha_nl if seg_nl_alpha is None else seg_nl_alpha)
        if seg_nl_rank is not None and seg_nl_alpha is None:
            eff_seg_nl_a = float(eff_seg_nl_r)
        eff_det_nl_r = int(rank_nl if det_nl_rank is None else det_nl_rank)
        eff_det_nl_a = float(alpha_nl if det_nl_alpha is None else det_nl_alpha)
        if det_nl_rank is not None and det_nl_alpha is None:
            eff_det_nl_a = float(eff_det_nl_r)
        if gamma_w0_inits is None:
            w0_inits = tuple([0.05] * (int(n_groups) - 1) + [0.35]) if int(n_groups) >= 2 else (0.35,)
        else:
            if len(gamma_w0_inits) != int(n_groups):
                raise ValueError(f"Expected {n_groups} gamma_w0_inits, got {len(gamma_w0_inits)}")
            w0_inits = tuple(float(x) for x in gamma_w0_inits)

        if seg_gamma_w0_inits is None:
            seg_w0_inits = w0_inits
        else:
            if len(seg_gamma_w0_inits) != int(n_groups):
                raise ValueError(f"Expected {n_groups} seg_gamma_w0_inits, got {len(seg_gamma_w0_inits)}")
            seg_w0_inits = tuple(float(x) for x in seg_gamma_w0_inits)

        if det_gamma_w0_inits is None:
            det_w0_inits = w0_inits
        else:
            if len(det_gamma_w0_inits) != int(n_groups):
                raise ValueError(f"Expected {n_groups} det_gamma_w0_inits, got {len(det_gamma_w0_inits)}")
            det_w0_inits = tuple(float(x) for x in det_gamma_w0_inits)

        seg_w0_mins = tuple([0.0] * int(n_groups)) if seg_gamma_w0_mins is None else tuple(float(x) for x in seg_gamma_w0_mins)
        det_w0_mins = tuple([0.0] * int(n_groups)) if det_gamma_w0_mins is None else tuple(float(x) for x in det_gamma_w0_mins)
        seg_w0_maxs = (
            tuple([None] * int(n_groups))
            if seg_gamma_w0_maxs is None
            else tuple(float(x) for x in seg_gamma_w0_maxs)
        )
        det_w0_maxs = (
            tuple([None] * int(n_groups))
            if det_gamma_w0_maxs is None
            else tuple(float(x) for x in det_gamma_w0_maxs)
        )
        self.seg_proj = nn.ModuleList([
            CLIPAnchoredLowRankHead(
                ln_post,
                clip_visual_proj,
                rank=rank,
                alpha=alpha,
                rank_nl=eff_seg_nl_r,
                alpha_nl=eff_seg_nl_a,
                nonlinear=nonlinear,
                gamma_w0_init=seg_w0_inits[g_idx],
                nl_negative_slope=nl_negative_slope,
                init_stage_ln_from_clip=(not stage_ln_clip_last_only) or (g_idx == int(n_groups) - 1),
                post_ln_mode=bool(post_ln_mode or (seg_stage2_post_ln and g_idx == int(n_groups) - 1)),
                adaptive_anchor_release=adaptive_anchor_release,
                nl_gate_max=nl_gate_max,
                nl_gate_init=nl_gate_init,
                gamma_w0_min=seg_w0_mins[g_idx],
                gamma_w0_max=seg_w0_maxs[g_idx],
                learnable_gamma_w0=(
                    False if (seg_w0_maxs[g_idx] is not None and seg_w0_maxs[g_idx] <= seg_w0_mins[g_idx]) else None
                ),
                smooth_gamma_w0=smooth_gamma_w0,
                nl_act=seg_nl_act,
                nl_dropout=head_nl_dropout,
            )
            for g_idx in range(int(n_groups))
        ])
        self.det_proj = nn.ModuleList([
            CLIPAnchoredLowRankHead(
                ln_post,
                clip_visual_proj,
                rank=rank,
                alpha=alpha,
                rank_nl=eff_det_nl_r,
                alpha_nl=eff_det_nl_a,
                nonlinear=nonlinear,
                gamma_w0_init=det_w0_inits[g_idx],
                nl_negative_slope=nl_negative_slope,
                init_stage_ln_from_clip=(not stage_ln_clip_last_only) or (g_idx == int(n_groups) - 1),
                post_ln_mode=post_ln_mode,
                nl_gate_max=nl_gate_max,
                nl_gate_init=nl_gate_init,
                gamma_w0_min=det_w0_mins[g_idx],
                gamma_w0_max=det_w0_maxs[g_idx],
                learnable_gamma_w0=(
                    False if (det_w0_maxs[g_idx] is not None and det_w0_maxs[g_idx] <= det_w0_mins[g_idx]) else None
                ),
                smooth_gamma_w0=smooth_gamma_w0,
                nl_act=det_nl_act,
                nl_dropout=head_nl_dropout,
            )
            for g_idx in range(int(n_groups))
        ])
        self.seg_layer_norms = nn.ModuleList(
            [nn.LayerNorm(c_out, bias=not bool(zero_head_ln_bias)) for _ in range(int(n_groups))]
        )
        self.det_layer_norms = nn.ModuleList(
            [nn.LayerNorm(c_out, bias=not bool(zero_head_ln_bias)) for _ in range(int(n_groups))]
        )


CLIPAnchoredWideHeadV7 = CLIPAnchoredLowRankHead
DualCLIPAnchoredWideHeadsV7 = DualCLIPAnchoredTaskHeads
