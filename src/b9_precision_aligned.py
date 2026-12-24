"""Spatial Precision-Aligned Folded-CLIP. No new parameters over B8-A."""

import torch
from torch.nn import functional as F

from src.b8_salient_coupled import SalientCoupledFolded
from src.scenario_b import normal_loss, orthogonal

COUNTS = {name: 2_051_076 for name in ("B9-A", "B9-B", "B9-C")}
NORMAL_WEIGHT = 0.10
AUX_WEIGHT = 0.15
TAU_UNIT = 2.0
LAMBDA_VAR = 0.05


def stage_sds(stages):
    # Training convention: difference in the native logit dtype, FP32 reductions.
    return tuple((z[:, 1] - z[:, 0]).float().flatten(1).std(dim=1, unbiased=False) for z in stages)


def stage_var_loss(stages, eps: float = 1e-4):
    """Match the two spreads per image. The fixed floor matters near zero."""
    s12, s24 = stage_sds(stages)
    return ((s12 + eps).log() - (s24 + eps).log()).square().mean()


def precision_weights(logits, power=2, bounded=False):
    """Bx2x2xHxW -> Bx2. No label, dataset or inter-image statistics."""
    margin = logits[:, :, 1].float() - logits[:, :, 0].float()
    sd = margin.flatten(2).std(dim=-1, unbiased=False)
    raw = (sd + 1e-6).pow(-power)
    w = raw / raw.sum(dim=1, keepdim=True)
    if bounded:
        w24 = w[:, 1].clamp(0.25, 0.75)
        return torch.stack((1 - w24, w24), dim=1)
    return w


class PrecisionAlignedFolded(SalientCoupledFolded):
    def __init__(self, clip, tokenize, arch):
        if arch not in COUNTS:
            raise ValueError(arch)
        super().__init__(clip, tokenize, "B8-A")
        self.arch = arch
        self.lambda_norm_sem = NORMAL_WEIGHT
        self.minimax = arch == "B9-C"
        self.lambda_var = 0.0 if arch == "B9-A" else LAMBDA_VAR
        if self.count_trainable_parameters() != COUNTS[arch]:
            raise ValueError(f"{arch} budget mismatch")

    def detection(self, grids, text, epoch):
        text = text.detach()
        axis = text[1, ..., 1].float() - text[0, ..., 0].float()
        margins = []
        for i, grid in enumerate((grids[0], grids[1].detach())):
            d = self.image_adapter["det_proj"][i](grid)
            d = self.image_adapter["det_layer_norms"][i](d)
            v = orthogonal(axis, self.axis[i])
            direction = F.normalize(axis, dim=-1) + v / (1 + v.square().sum(-1, keepdim=True)).sqrt()
            unit_dir = F.normalize(direction, dim=-1)
            cos_p = (F.normalize(d.float(), dim=-1) * unit_dir.unsqueeze(1)).sum(-1)
            pooled = (F.softmax(TAU_UNIT * cos_p, dim=-1) * cos_p).sum(-1)
            scale, bias = self.calibration[i]
            margins.append(scale.exp() * pooled + bias)
        return torch.stack(margins).mean(0)

    def forward(self, images, names, mask, epoch):
        if self.use_geo:
            raise RuntimeError("B9 training requires F0")
        bank = {c: self.prototype("VisA", c, images.device) for c in sorted(set(names))}
        text = torch.stack([bank[c] for c in names], 1)
        grids, refs, seg = self.visual(images, True)
        norm = torch.stack([normal_loss(g, f, mask) for g, f in zip(grids, refs)]).mean()
        stages = self.stage_logits(seg, text)
        up = [self.upsample(z) for z in stages]
        fused = torch.stack(up).mean(0).softmax(1)
        result = fused, self.detection(grids, text, epoch), norm, stages
        if self.minimax:
            return (*result, up[0].softmax(1), up[1].softmax(1))
        return result
