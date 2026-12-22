"""B7 cross-stage detection and matched same-stage controls."""
import torch
from torch.nn import functional as F

from src.b6_asymmetric_folded import HierarchicallyAsymmetricFolded
from src.scenario_b import normal_loss, orthogonal

COUNTS = {name: 2_051_076 for name in ("B7-A", "B7-B", "B7-C", "B7-D")}
CONTROL_COUNTS = {"B7-E": 2_051_076, "B7-F": 2_051_076}
NORMAL_WEIGHT = 0.10
TAU = 5.0


def geometric_consensus(first, second):
    """Per-stage, decoded logits. No clamp at inference and no sqrt in backward."""
    m12 = first[:, 1].float() - first[:, 0].float()
    m24 = second[:, 1].float() - second[:, 0].float()
    return torch.exp(0.5 * (F.logsigmoid(m12) + F.logsigmoid(m24)))


class UnifiedAsymmetricFolded(HierarchicallyAsymmetricFolded):
    def __init__(self, clip, tokenize, arch):
        budgets = COUNTS | CONTROL_COUNTS
        if arch not in budgets:
            raise ValueError(arch)
        super().__init__(clip, tokenize, "B6-B")
        self.arch = arch
        self.lambda_norm_sem = NORMAL_WEIGHT
        self.use_geo = arch in ("B7-B", "B7-C", "B7-E")
        self.minimax = arch in ("B7-D", "B7-F")
        if self.count_trainable_parameters() != budgets[arch]:
            raise ValueError(f"{arch} budget mismatch")

    def stage_logits(self, seg, text):
        bank = torch.stack([text[0, ..., 0], text[1, ..., 1]], dim=-1)
        return [((10 * v) @ bank).transpose(1, 2).reshape(len(v), 2, 37, 37) for v in seg]

    def detection(self, grids, text, epoch):
        if self.arch in CONTROL_COUNTS:
            # B6-B already detaches text and the late grid at every epoch.
            return super().detection(grids, text, epoch)
        text = text.detach()
        axis = text[1, ..., 1].float() - text[0, ..., 0].float()
        margins = []
        for i, grid in enumerate((grids[0], grids[1].detach())):
            d = self.image_adapter["det_proj"][i](grid)
            d = self.image_adapter["det_layer_norms"][i](d)
            d = F.normalize(d.float(), dim=-1)
            v = orthogonal(axis, self.axis[i])
            direction = F.normalize(axis, dim=-1) + v / (1 + v.square().sum(-1, keepdim=True)).sqrt()
            corrected = F.normalize(direction, dim=-1) * axis.norm(dim=-1, keepdim=True)
            if self.arch == "B7-C":
                scores = (d * corrected.unsqueeze(1)).sum(-1)
                pooled = (F.softmax(TAU * scores, dim=-1) * scores).sum(-1)
            else:
                pooled = (d.mean(1) * corrected).sum(-1)
            scale, bias = self.calibration[i]
            margins.append(scale.exp() * pooled + bias)
        return torch.stack(margins).mean(0)

    def forward(self, images, names, mask, epoch):
        bank = {c: self.prototype("VisA", c, images.device) for c in sorted(set(names))}
        text = torch.stack([bank[c] for c in names], 1)
        grids, refs, seg = self.visual(images, True)
        norm = torch.stack([normal_loss(g, f, mask) for g, f in zip(grids, refs)]).mean()
        up = [self.upsample(z) for z in self.stage_logits(seg, text)]
        if self.use_geo:
            p = geometric_consensus(*up).clamp(1e-6, 1 - 1e-6)
            fused = torch.stack([1 - p, p], 1)
        else:
            fused = torch.stack(up).mean(0).softmax(1)
        result = (fused, self.detection(grids, text, epoch), norm)
        if self.minimax:
            return (*result, up[0].softmax(1), up[1].softmax(1))
        return result

    def decode(self, stages, domain):
        """Use the original decoder for F0 and single-stage diagnostics."""
        geo = self.use_geo and len(stages) == 2
        if domain == "agnostic":
            if not geo:
                return self.stationary(stages, img_size=518, test_mode=True)
            # Same FP32 linear operator as stationary_multiscale, before softmax.
            with torch.autocast(stages[0].device.type, enabled=False):
                up = [F.interpolate(self.stationary._smooth_tensor(z.float(), z.float()),
                                    size=518, mode="bilinear", align_corners=True) for z in stages]
        else:
            up = [self.upsample(z, domain) for z in stages]
        if geo:
            return geometric_consensus(*up)
        return torch.stack(up).mean(0).softmax(1)[:, 1]

    def forward_predict(self, images, *, dataset_name, class_names, test_mode, force_dense,
                        extra_decoder_modes=()):
        grids, _, seg = self.visual(images, False)
        text = torch.stack([self.cache[c] for c in class_names], 1)
        stages = self.stage_logits(seg, text)
        domain = "Industrial" if self.decoder.decoder_mode == "fixed_7x7" else "Medical"
        primary = self.decode(stages, domain)
        scores = self.detection(grids, text, 20).sigmoid()
        if not extra_decoder_modes:
            return primary, scores
        return primary, scores, {"stationary_multiscale": self.decode(stages, "agnostic")}
