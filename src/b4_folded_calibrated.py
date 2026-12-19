"""B-4: upstream uses unscaled two-class CE. Temperature is an ablation."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from src.b3_asymmetric_folded import AsymmetricFolded, TAGS, load_adapter
from src.scenario_b import normal_loss

COUNTS = {"S1": 2445324, "S2": 2445324, "S3": 2561038}
LAMBDA = {"S1": .02, "S2": .05, "S3": .02}


class CalibratedFolded(AsymmetricFolded):
    def __init__(self, clip, tokenize, arch):
        # Reuse only the B-3 head construction. No feature detaches in detection.
        super().__init__(clip, tokenize, "R2" if arch == "S3" else "R1")
        self.arch = arch
        self.lambda_norm_sem = LAMBDA[arch]
        self.calibration = nn.Parameter(torch.tensor([[math.log(10.), 0.]] * len(self.image_levels)))
        if self.count_trainable_parameters() != COUNTS[arch]:
            raise ValueError(f"{arch} budget mismatch")

    def visual(self, images, teacher):
        # Same token path for training and inherited forward_predict.
        cls = [] if self.arch == "S3" else None
        grids, refs, seg = super().visual(images, teacher, cls_tokens=cls)
        return (grids, cls), refs, seg

    def detection(self, features, text, epoch):
        grids, cls = features
        margins = []
        for i, grid in enumerate(grids):
            head = self.image_adapter["det_proj"][i]
            ln = self.image_adapter["det_layer_norms"][i]
            if self.arch == "S3":
                tokens = torch.cat((cls[i][:, None], grid), 1)
                unit = F.normalize(head(tokens.float(), out_ln=ln), dim=-1)
                pooled = .5 * (unit[:, 0] + unit[:, 1:].mean(1))
            else:
                pooled = F.normalize(ln(head(grid)).float(), dim=-1).mean(1)
            axis = text[i, ..., 1].float() - text[i, ..., 0].float()
            log_scale, bias = self.calibration[i]
            margins.append(log_scale.exp() * (pooled * axis).sum(-1) + bias)
        return torch.stack(margins).mean(0)

    def forward(self, images, names, mask, epoch):
        bank = {c: self.prototype("VisA", c, images.device) for c in sorted(set(names))}
        text = torch.stack([bank[c] for c in names], 1)
        features, refs, seg = self.visual(images, True)
        grids, _ = features
        norm = torch.stack([normal_loss(x, y, mask) for x, y in zip(grids, refs)]).mean()
        return self.vision_text_fusion_gate_seg(seg, text), self.detection(features, text, epoch), norm
