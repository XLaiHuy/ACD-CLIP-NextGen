"""B5: strong normal-only anchoring with two fixed detection gradient routes."""
import torch
from torch.nn import functional as F

from src.scenario_b import ScenarioB

COUNTS = {"B5-1": 2_445_320, "B5-2": 2_446_860}
NORMAL_WEIGHT = 0.10


class TextProtectedFolded(ScenarioB):
    def __init__(self, clip, tokenize, arch):
        if arch not in COUNTS:
            raise ValueError(f"Unknown B5 arm: {arch}")
        super().__init__(clip, tokenize, "B-B")
        self.arch = arch
        self.lambda_norm_sem = NORMAL_WEIGHT
        if arch == "B5-1":
            del self.axis, self.calibration
        if self.count_trainable_parameters() != COUNTS[arch]:
            raise ValueError(f"Unexpected parameter count for {arch}")

    def detection(self, grids, text, epoch):
        if self.arch == "B5-2":
            # Only this branch loses the text gradient. Both grids remain live.
            return self._calibrated_detection(grids, text.detach())

        # Match R1's order of operations, including BF16 matmul before subtraction.
        scores = []
        for i, grid in enumerate(grids):
            projected = self.image_adapter["det_proj"][i](grid)
            tokens = self.image_adapter["det_layer_norms"][i](projected)
            pooled = F.normalize(tokens, dim=-1).mean(1)
            scores.append((pooled[:, None] @ text[i]).squeeze(1))
        logits = torch.stack(scores).mean(0).float()
        return logits[:, 1] - logits[:, 0]

    @torch.no_grad()
    def scales(self):
        if self.arch == "B5-1":
            return [1., 1.]
        scales = self.calibration[:, 0].exp()
        if not torch.isfinite(scales).all():
            raise FloatingPointError("Nonfinite detection scale")
        return scales.tolist()
