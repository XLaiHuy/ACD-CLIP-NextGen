"""B-1 spatial variants. Private training never sends gradients to the v12 path."""
import math

import torch
from torch import nn
from torch.nn import functional as F

COUNTS = {"arch3": 5_300_122, "arch1": 3_867_546, "arch2": 5_651_482}
# For each kernel: channels before, between and after the spatial convolutions.
WIDTHS = {"arch1": ((64, 168), (64, 128)),
          "arch2": ((140, 104, 140), (140, 112, 140)),
          "arch3": ((256, 32, 256), (256, 32, 256))}


def peak_preserve(anchor, refined):
    """Preserve each image's maximum exactly, including flat/zero maps."""
    peak = anchor.amax((-2, -1), keepdim=True)
    high = refined.amax((-2, -1), keepdim=True)
    return torch.where(high > 0, (refined / high.clamp_min(torch.finfo(refined.dtype).tiny)) * peak, anchor)


class Spatial(nn.Module):
    """Factorized 3/5-kernel residual using the v12 sequence-first grid interface."""
    def __init__(self, arch):
        super().__init__()
        self.groups = 1
        self.lora_rank = WIDTHS[arch][0][0]
        dim = 1024 if arch == "arch2" else 768
        self.paths = nn.ModuleList()
        for kernel, widths in zip((3, 5), WIDTHS[arch]):
            layers = [nn.Conv2d(dim, widths[0], 1, bias=False)]
            for a, b in zip(widths, widths[1:]):
                layers.extend([nn.Conv2d(a, b, kernel, padding=kernel//2, bias=False), nn.SiLU()])
            layers.append(nn.Conv2d(widths[-1], dim, 1, bias=False))
            nn.init.zeros_(layers[-1].weight)
            self.paths.append(nn.Sequential(*layers))

    def forward(self, tokens):
        n, batch, dim = tokens.shape
        side = math.isqrt(n)
        grid = tokens.permute(1, 2, 0).reshape(batch, dim, side, side)
        delta = self.paths[0](grid) + self.paths[1](grid)
        return delta.flatten(2).permute(2, 0, 1)


def phase(arch, epoch):
    if arch == "arch2":
        return "shared"
    return "v12" if arch == "arch3" and epoch <= 12 else "private"


def spec(arch, epoch):
    return dict(arch=arch, phase=phase(arch, epoch), epoch=epoch, widths=WIDTHS[arch],
                kernels=(3, 5), rf=5 if arch == "arch1" else 9,
                start_epoch=13 if arch == "arch3" else 1,
                peak_preservation=arch != "arch2", lr=1e-3, gamma=.90,
                parameters=COUNTS[arch], version=1)


def install(model, arch):
    if model.n_groups != 2:
        raise ValueError("B-1 requires v12 N=2")
    device = next(model.parameters()).device
    # Instantiate on CPU without advancing the backbone or dataloader RNG streams.
    with torch.random.fork_rng(devices=[]):
        branches = nn.ModuleList([Spatial(arch) for _ in range(2)]).to(device)
    model.b1_arch = arch
    if arch == "arch2":
        model.dw_adapters = branches
    else:
        model.private = branches
    count = model.count_trainable_parameters()
    if count != COUNTS[arch] or count > 6_640_000:
        raise ValueError(f"{arch}: trainable={count}, expected {COUNTS[arch]}")


def restore(model, payload):
    config = payload["b1"]
    arch = config["arch"]
    if config != spec(arch, payload["epoch"]) or arch != model.b1_arch:
        raise ValueError("Incompatible B-1 checkpoint")
    if hasattr(model, "private"):
        model.private.load_state_dict(payload["private_state"], strict=True)
    model.b1_phase = config["phase"]


def residual(branch, patches, prototypes):
    tokens = patches.detach().float().transpose(0, 1)
    with torch.autocast(device_type=tokens.device.type, enabled=False):
        delta = branch(tokens).transpose(0, 1)
        return torch.bmm(delta, prototypes.detach().float())
