"""B10. Smooth bounded calibration, optional classification gradient isolation."""

import math
import torch
from torch.nn import functional as F

from src.b9_precision_aligned import PrecisionAlignedFolded, TAU_UNIT
from src.scenario_b import orthogonal

COUNTS = {name: 2_051_076 for name in ("B10-A", "B10-B", "B10-C")}
SCALE_MIN = 0.5
SCALE_MAX = 2.5
SCALE_INIT_OFFSET = -math.log(3.0)


def bounded_scale(raw: torch.Tensor) -> torch.Tensor:
    """Evaluate the shifted logistic with a stable derivative on both tails.

    Positive x uses 1-sigmoid(-x) so backward never subtracts rounded ones.
    Only the two scalars use FP64 intermediates. When a result rounds to an
    endpoint return its nearest interior FP32 neighbour, retaining the
    analytic logistic gradient. FP32 cannot distinguish adjacent tail values.
    """
    x = raw.float().double() + SCALE_INIT_OFFSET
    p = torch.where(x > 0, 1.0 - torch.sigmoid(-x), torch.sigmoid(x))
    s = (SCALE_MIN + (SCALE_MAX - SCALE_MIN) * p).float()
    # The next FP32 values inside the open interval are 0.5+2^-24 and 2.5-2^-22.
    inward = (s == SCALE_MIN).float() * 2**-24 - (s == SCALE_MAX).float() * 2**-22
    return s + inward


class BoundedDecoupledFolded(PrecisionAlignedFolded):
    def __init__(self, clip, tokenize, arch):
        if arch not in COUNTS:
            raise ValueError(arch)
        super().__init__(clip, tokenize, "B9-A")
        self.arch = arch
        self.minimax = arch in ("B10-B", "B10-C")
        self.detach_early_det = arch == "B10-C"
        if self.count_trainable_parameters() != COUNTS[arch]:
            raise ValueError(f"{arch} budget mismatch")

    def scales(self):
        return bounded_scale(self.calibration.detach()[:, 0]).tolist()

    def forward(self, images, names, mask, epoch):
        if self.use_geo or self.lambda_var != 0.0:
            raise RuntimeError("B10 requires F0 and lambda_var=0")
        return super().forward(images, names, mask, epoch)

    def detection(self, grids, text, epoch):
        text = text.detach()
        axis = text[1, ..., 1].float() - text[0, ..., 0].float()
        g0 = grids[0].detach() if self.detach_early_det else grids[0]
        scales = bounded_scale(self.calibration[:, 0])
        margins = []
        for i, grid in enumerate((g0, grids[1].detach())):
            d = self.image_adapter["det_proj"][i](grid)
            d = self.image_adapter["det_layer_norms"][i](d)
            v = orthogonal(axis, self.axis[i])
            direction = (
                F.normalize(axis, dim=-1)
                + v / (1 + v.square().sum(-1, keepdim=True)).sqrt()
            )
            unit_dir = F.normalize(direction, dim=-1)
            cos_p = (F.normalize(d.float(), dim=-1) * unit_dir.unsqueeze(1)).sum(-1)
            pooled = (F.softmax(TAU_UNIT * cos_p, dim=-1) * cos_p).sum(-1)
            margins.append(scales[i] * pooled + self.calibration[i, 1])
        return torch.stack(margins).mean(0)
