"""B11. CLIP-anchored detection with optional equal-weight CLS readout."""

import torch
from torch import nn
from torch.nn import functional as F

from src.b9_precision_aligned import TAU_UNIT
from src.b10_bounded_decoupled import BoundedDecoupledFolded, bounded_scale
from src.modules.clip_anchored_heads import CLIPAnchoredLowRankHead
from src.scenario_b import normal_loss, orthogonal

COUNTS = dict.fromkeys(("B11-A", "B11-B"), 1_478_278)


def refresh_det_heads(model):
    """In-place adapter restores bypass the heads' load_state_dict hooks."""
    for head in model.image_adapter["det_proj"]:
        head.clear_folded()
        if not model.training:
            head.fold_weights()


class AnchoredDetFolded(BoundedDecoupledFolded):
    def __init__(self, clip, tokenize, arch):
        if arch not in COUNTS:
            raise ValueError(arch)
        super().__init__(clip, tokenize, "B10-A")
        self.arch = arch
        self.use_cls = arch == "B11-B"
        with torch.random.fork_rng(devices=[]):
            self.image_adapter["det_proj"] = nn.ModuleList(
                CLIPAnchoredLowRankHead(
                    clip.visual.ln_post,
                    clip.visual.proj,
                    rank=32,
                    alpha=32.0,
                    rank_nl=64,
                    alpha_nl=64.0,
                    nl_act="tanh",
                    nl_gate_max=0.35,
                    nl_gate_init=-1.1,
                    post_ln_mode=True,
                    init_stage_ln_from_clip=True,
                )
                for _ in self.image_levels
            )
            self.image_adapter["det_layer_norms"] = nn.ModuleList(
                nn.LayerNorm(768, bias=False) for _ in self.image_levels
            )
        count = self.count_trainable_parameters()
        if count != COUNTS[arch]:
            raise ValueError(f"{arch} budget mismatch: {count}")

    def visual(self, images, teacher):
        cls = [] if self.use_cls else None
        grids, refs, seg = super().visual(images, teacher, cls_tokens=cls)
        return (grids, cls), refs, seg

    def forward(self, images, names, mask, epoch):
        if self.use_geo or self.lambda_var != 0.0 or self.minimax:
            raise RuntimeError("B11 requires F0, lambda_var=0 and no minimax")
        bank = {c: self.prototype("VisA", c, images.device) for c in sorted(set(names))}
        text = torch.stack([bank[c] for c in names], 1)
        features, refs, seg = self.visual(images, True)
        grids, _ = features
        norm = torch.stack(
            [normal_loss(g, f, mask) for g, f in zip(grids, refs)]
        ).mean()
        stages = self.stage_logits(seg, text)
        up = [self.upsample(z) for z in stages]
        fused = torch.stack(up).mean(0).softmax(1)
        return fused, self.detection(features, text, epoch), norm, stages

    def detection(self, features, text, epoch):
        grids, cls = features
        text = text.detach()
        axis = text[1, ..., 1].float() - text[0, ..., 0].float()
        scales = bounded_scale(self.calibration[:, 0])
        margins = []
        for i, grid in enumerate((grids[0], grids[1].detach())):
            head = self.image_adapter["det_proj"][i]
            ln = self.image_adapter["det_layer_norms"][i]
            v = orthogonal(axis, self.axis[i])
            direction = (
                F.normalize(axis, dim=-1)
                + v / (1 + v.square().sum(-1, keepdim=True)).sqrt()
            )
            unit_dir = F.normalize(direction, dim=-1)
            tokens = grid
            if self.use_cls:
                # Only the late CLS has a path back to the stage-12 adapter.
                c_tok = cls[0] if i == 0 else cls[1].detach()
                tokens = torch.cat((c_tok[:, None], grid), dim=1)
            unit = F.normalize(head(tokens.float(), out_ln=ln).float(), dim=-1)
            cos = (unit * unit_dir.unsqueeze(1)).sum(-1)
            patches = cos[:, 1:] if self.use_cls else cos
            pooled = (F.softmax(TAU_UNIT * patches, dim=-1) * patches).sum(-1)
            if self.use_cls:
                pooled = 0.5 * cos[:, 0] + 0.5 * pooled
            margins.append(scales[i] * pooled + self.calibration[i, 1])
        return torch.stack(margins).mean(0)
