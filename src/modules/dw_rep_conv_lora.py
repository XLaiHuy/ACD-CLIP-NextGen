"""Module Group A (M1a): DW-RepConvLoRA with exact eval-time structural re-parameterization."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AddWeight(nn.Module):
    """Channel-wise residual blend matching ACD-CLIP's m_i_w interface."""

    def __init__(self, adapt_weight: float = 0.20, d_model: int = 1024, change_x: bool = True):
        super().__init__()
        self.i_w = nn.Parameter(torch.ones(1, 1, d_model) * float(adapt_weight))
        self.change_x = bool(change_x)

    def forward(self, x: torch.Tensor, adapt_out: torch.Tensor) -> torch.Tensor:
        w = self.i_w.to(dtype=x.dtype, device=x.device)
        if not self.change_x:
            return x + w * adapt_out
        return (1.0 - w) * x + w * adapt_out


class DWRepConvLoRA(nn.Module):
    """Re-parameterizable Multi-Scale ConvLoRA (r=16, groups=1 cross-channel 3x3 || 5x5 -> single 5x5 at eval).

    Purely linear and bias/identity-free by default (zero DC offset & zero SiLU rectification)
    to eliminate ACD-CLIP's 6.29M fusion_conv while keeping ||u|| unsaturated via c_in^-0.5 init & alpha=1.0.
    """

    def __init__(
        self,
        c_in: int = 1024,
        c_out: int = 1024,
        lora_rank: int = 16,
        lora_alpha: float = 1.0,
        groups: int = 1,
        use_silu: bool = False,
        use_bias: bool = False,
        use_id_branch: bool = False,
    ):
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.groups = int(groups)
        self.use_silu = bool(use_silu)
        self.use_bias = bool(use_bias)
        self.use_id_branch = bool(use_id_branch)
        if self.groups <= 0 or (self.lora_rank % self.groups) != 0:
            raise ValueError(f"groups={self.groups} must divide lora_rank={self.lora_rank}")
        self.lora_scale = self.lora_alpha / (self.lora_rank ** 0.5)

        self.lora_A = nn.Parameter(torch.empty(self.c_in, self.lora_rank))
        self.dw_3x3 = nn.Conv2d(
            self.lora_rank, self.lora_rank, kernel_size=3, stride=1, padding=1, groups=self.groups, bias=self.use_bias
        )
        self.dw_5x5 = nn.Conv2d(
            self.lora_rank, self.lora_rank, kernel_size=5, stride=1, padding=2, groups=self.groups, bias=self.use_bias
        )
        if self.use_id_branch:
            self.id_scale = nn.Parameter(torch.ones(1, self.lora_rank, 1, 1))
        else:
            self.register_parameter("id_scale", None)
        self.act = nn.SiLU() if self.use_silu else nn.Identity()
        self.lora_B = nn.Parameter(torch.empty(self.lora_rank, self.c_out))

        self._folded_dw_weight: torch.Tensor | None = None
        self._folded_dw_bias: torch.Tensor | None = None
        self.init_weights()
        self.register_load_state_dict_post_hook(self._post_load_state_dict_hook)

    @property
    def conv_3x3(self) -> nn.Conv2d:
        return self.dw_3x3

    @property
    def conv_5x5(self) -> nn.Conv2d:
        return self.dw_5x5

    @staticmethod
    def _post_load_state_dict_hook(module: "DWRepConvLoRA", incompatible_keys) -> None:
        module.clear_reparameterized()
        if not module.training:
            module.reparameterize()

    def init_weights(self) -> None:
        # Always scale lora_A by 1/sqrt(c_in) so ||u|| stays inside the unsaturated trust region
        bound = 1.0 / math.sqrt(float(self.c_in))
        nn.init.uniform_(self.lora_A, -bound, bound)
        nn.init.zeros_(self.lora_B)
        if not self.use_silu:
            nn.init.kaiming_normal_(self.dw_3x3.weight, mode="fan_in", nonlinearity="linear")
            nn.init.kaiming_normal_(self.dw_5x5.weight, mode="fan_in", nonlinearity="linear")
        else:
            nn.init.kaiming_uniform_(self.dw_3x3.weight, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.dw_5x5.weight, a=math.sqrt(5))
        if self.dw_3x3.bias is not None:
            nn.init.zeros_(self.dw_3x3.bias)
        if self.dw_5x5.bias is not None:
            nn.init.zeros_(self.dw_5x5.bias)
        with torch.no_grad():
            branch_scale = 1.0 / math.sqrt(3.0 if self.use_id_branch else 2.0)
            self.dw_3x3.weight.mul_(branch_scale)
            self.dw_5x5.weight.mul_(branch_scale)
        if self.id_scale is not None:
            nn.init.ones_(self.id_scale)

    def get_reparameterized_kernel(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fold parallel linear branches (3x3 + 5x5 [+ optional id_scale]) into one 5x5 conv kernel."""
        w_eff = F.pad(self.dw_3x3.weight, (1, 1, 1, 1)) + self.dw_5x5.weight
        if self.use_id_branch and self.id_scale is not None:
            id_kernel = torch.zeros_like(self.dw_5x5.weight)
            ar = torch.arange(self.lora_rank, device=w_eff.device)
            in_per_group = self.lora_rank // self.groups
            id_kernel[ar, ar % in_per_group, 2, 2] = self.id_scale.reshape(-1)
            w_eff = w_eff + id_kernel
        b_eff = (
            self.dw_3x3.bias + self.dw_5x5.bias
            if (self.use_bias and self.dw_3x3.bias is not None and self.dw_5x5.bias is not None)
            else None
        )
        return w_eff, b_eff

    def reparameterize(self) -> None:
        with torch.no_grad():
            w_eff, b_eff = self.get_reparameterized_kernel()
            self._folded_dw_weight = w_eff.detach().clone()
            self._folded_dw_bias = None if b_eff is None else b_eff.detach().clone()

    def clear_reparameterized(self) -> None:
        self._folded_dw_weight = None
        self._folded_dw_bias = None

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.clear_reparameterized()
        else:
            self.reparameterize()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward on contiguous patch grid tokens x: [H*W, B, C_in] -> [H*W, B, C_out]."""
        n_patches, batch_size, _ = x.shape
        grid_h = int(math.isqrt(n_patches))
        if grid_h * grid_h != n_patches:
            raise ValueError(f"Expected square patch grid, got {n_patches} tokens")

        down = x @ self.lora_A.to(dtype=x.dtype, device=x.device)  # [H*W, B, r]
        spatial = down.permute(1, 2, 0).contiguous().view(batch_size, self.lora_rank, grid_h, grid_h)

        if not self.training and self._folded_dw_weight is not None:
            folded_bias = (
                None
                if self._folded_dw_bias is None
                else self._folded_dw_bias.to(dtype=spatial.dtype, device=spatial.device)
            )
            mixed = F.conv2d(
                spatial,
                self._folded_dw_weight.to(dtype=spatial.dtype, device=spatial.device),
                folded_bias,
                stride=1,
                padding=2,
                groups=self.groups,
            )
        else:
            mixed = self.dw_3x3(spatial) + self.dw_5x5(spatial)
            if self.use_id_branch and self.id_scale is not None:
                mixed = mixed + spatial * self.id_scale.to(dtype=spatial.dtype, device=spatial.device)

        activated = self.act(mixed)
        flat = activated.view(batch_size, self.lora_rank, n_patches).permute(2, 0, 1).contiguous()
        out = (flat @ self.lora_B.to(dtype=flat.dtype, device=flat.device)) * self.lora_scale
        return out


RepConvLoRA = DWRepConvLoRA
RepConvLoRAV7 = DWRepConvLoRA
