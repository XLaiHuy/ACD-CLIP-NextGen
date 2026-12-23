"""B8. Static segmentation prototypes and saliency-weighted detection."""
import torch
from torch.nn import functional as F

from src.b7_unified_asymmetric import UnifiedAsymmetricFolded
from src.scenario_b import normal_loss, orthogonal

COUNTS = {name: 2_051_076 for name in ("B8-A", "B8-B", "B8-C", "B8-D")}
NORMAL_WEIGHT = 0.10
TAU = 5.0
AUX_WEIGHT = 0.15


class SalientCoupledFolded(UnifiedAsymmetricFolded):
    def __init__(self, clip, tokenize, arch):
        if arch not in COUNTS:
            raise ValueError(arch)
        # B7-A creates the unmodified static B6-B parameter set in the same RNG order.
        super().__init__(clip, tokenize, "B7-A")
        self.arch = arch
        self.lambda_norm_sem = NORMAL_WEIGHT
        self.use_geo = False
        self.minimax = arch == "B8-C"
        if self.count_trainable_parameters() != COUNTS[arch]:
            raise ValueError(f"{arch} budget mismatch")

    def detection(self, grids, text, epoch):
        text = text.detach()
        margins = []
        for i, grid in enumerate((grids[0], grids[1].detach())):
            if self.arch == "B8-B":
                axis = text[i, ..., 1].float() - text[i, ..., 0].float()
            else:
                axis = text[1, ..., 1].float() - text[0, ..., 0].float()
            d = self.image_adapter["det_proj"][i](grid)
            d = self.image_adapter["det_layer_norms"][i](d)
            v = orthogonal(axis, self.axis[i])
            direction = F.normalize(axis, dim=-1) + v / (1 + v.square().sum(-1, keepdim=True)).sqrt()
            corrected = F.normalize(direction, dim=-1) * axis.norm(dim=-1, keepdim=True)
            s_p = (F.normalize(d.float(), dim=-1) * corrected.unsqueeze(1)).sum(-1)
            pooled = (F.softmax(TAU * s_p, dim=-1) * s_p).sum(-1)
            scale, bias = self.calibration[i]
            margins.append(scale.exp() * pooled + bias)
        return torch.stack(margins).mean(0)

    def forward(self, images, names, mask, epoch):
        if self.use_geo:
            raise RuntimeError("B8 training requires F0")
        bank = {c: self.prototype("VisA", c, images.device) for c in sorted(set(names))}
        text = torch.stack([bank[c] for c in names], 1)
        grids, refs, seg = self.visual(images, True)
        norm = torch.stack([normal_loss(g, f, mask) for g, f in zip(grids, refs)]).mean()
        up = [self.upsample(z) for z in self.stage_logits(seg, text)]
        fused = torch.stack(up).mean(0).softmax(1)
        result = fused, self.detection(grids, text, epoch), norm
        if self.minimax:
            return *result, up[0].softmax(1), up[1].softmax(1)
        if self.arch == "B8-D":
            return *result, up[0].softmax(1)
        return result
