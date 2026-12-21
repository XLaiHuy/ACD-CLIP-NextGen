"""Hierarchically asymmetric folded CLIP, with epoch-independent routing."""
import torch
from torch.nn import functional as F

from src.scenario_b import ScenarioB, normal_loss
from b2_upstream.model.adapter import gaussian_blur2d

COUNTS = {"B6-A": 2_446_860, "B6-B": 2_051_076, "B6-C": 2_446_860}
NORMAL_WEIGHT = .10


class HierarchicallyAsymmetricFolded(ScenarioB):
    def __init__(self, clip, tokenize, arch):
        if arch not in COUNTS:
            raise ValueError(arch)
        super().__init__(clip, tokenize, "B-B")
        self.arch = arch
        self.lambda_norm_sem = NORMAL_WEIGHT
        if arch == "B6-B":
            del self.image_adapter["vision_text_gate"]
        if self.count_trainable_parameters() != COUNTS[arch]:
            raise ValueError(f"{arch} budget mismatch")

    def scales(self):
        return self.calibration.detach()[:, 0].exp().tolist()

    def detection(self, grids, text, epoch):
        return self._calibrated_detection([grids[0], grids[1].detach()], text.detach())

    def stage_logits(self, seg, text):
        out = []
        for i, v in enumerate(seg):
            if self.arch == "B6-B":
                bank = torch.stack([text[0, ..., 0], text[1, ..., 1]], dim=-1)
            else:
                gate = self.image_adapter["vision_text_gate"][i]
                w = gate(v.mean(1, keepdim=True)).view(len(v), 2, 2).softmax(1)
                bank = (text.transpose(0, 1) * w.unsqueeze(2)).sum(1)
            out.append(((10 * v) @ bank).transpose(1, 2).reshape(len(v), 2, 37, 37))
        return out

    @staticmethod
    def upsample(logits, domain=None):
        if domain is not None:
            k, s = (7, 1.) if domain == "Industrial" else (9, 1.5)
            logits = gaussian_blur2d(logits, (k, k), (s, s))
        return F.interpolate(logits, size=518, mode="bilinear", align_corners=True)

    def forward(self, images, names, mask, epoch):
        bank = {c: self.prototype("VisA", c, images.device) for c in sorted(set(names))}
        text = torch.stack([bank[c] for c in names], 1)
        grids, refs, seg = self.visual(images, True)
        norm = torch.stack([normal_loss(g, f, mask) for g, f in zip(grids, refs)]).mean()
        up = [self.upsample(z) for z in self.stage_logits(seg, text)]
        fused = torch.stack(up).mean(0).softmax(1)
        result = (fused, self.detection(grids, text, epoch), norm)
        if self.arch == "B6-C":
            return (*result, up[0].softmax(1), up[1].softmax(1))
        return result

    def forward_predict(self, images, *, dataset_name, class_names, test_mode, force_dense,
                        extra_decoder_modes=()):
        grids, _, seg = self.visual(images, False)
        text = torch.stack([self.cache[c] for c in class_names], 1)
        stages = self.stage_logits(seg, text)
        domain = "Industrial" if self.decoder.decoder_mode == "fixed_7x7" else "Medical"
        up = [self.upsample(z, domain) for z in stages]
        primary = torch.stack(up).mean(0).softmax(1)[:, 1]
        scores = self.detection(grids, text, 20).sigmoid()
        if not extra_decoder_modes:
            return primary, scores
        return primary, scores, {
            "stationary_multiscale": self.stationary(stages, img_size=518, test_mode=True)
        }
