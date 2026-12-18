"""B-3. Keep B-0 pooling, score scale and task losses common to all arms."""
import torch
from torch import nn
from torch.nn import functional as F
from src.scenario_b import ScenarioB, normal_loss, restore
from src.modules.clip_anchored_heads import CLIPAnchoredLowRankHead

COUNTS = {"R1": 2445320, "R2": 2561034, "R3": 2561034}
LAMBDA = {"R1": 0., "R2": 0., "R3": .02}
TAGS = {"e12": 12, "e20": 20, "e20_ema": 20}


class AsymmetricFolded(ScenarioB):
    def __init__(self, clip, tokenize, arch):
        super().__init__(clip, tokenize, "B-B")
        del self.calibration, self.axis
        self.arch = arch
        self.lambda_norm_sem = LAMBDA[arch]
        if arch != "R1":
            # Head initialization must not advance shared augmentation RNG.
            with torch.random.fork_rng(devices=[]):
                self.image_adapter["det_proj"] = nn.ModuleList([
                    CLIPAnchoredLowRankHead(
                        clip.visual.ln_post, clip.visual.proj, rank=32, alpha=32.,
                        rank_nl=256, alpha_nl=256., nl_act="tanh", nl_gate_max=.35,
                        nl_gate_init=-1.1, post_ln_mode=True, init_stage_ln_from_clip=True,
                    ) for _ in self.image_levels])
                self.image_adapter["det_layer_norms"] = nn.ModuleList(
                    nn.LayerNorm(768, bias=False) for _ in self.image_levels)
        if self.count_trainable_parameters() != COUNTS[arch]:
            raise ValueError(f"{arch} budget mismatch {self.count_trainable_parameters()}")

    def detection(self, grids, text, epoch):
        scores = []
        for i, grid in enumerate(grids):
            head = self.image_adapter["det_proj"][i]
            ln = self.image_adapter["det_layer_norms"][i]
            if self.arch == "R1":
                feat, proto = ln(head(grid)), text[i]
            else:
                feat, proto = head(grid.detach().float(), out_ln=ln), text[i].detach()
            pooled = F.normalize(feat, dim=-1).mean(1)
            scores.append((pooled[:, None] @ proto).squeeze(1))
        logits = torch.stack(scores).mean(0).float()
        return logits[:, 1] - logits[:, 0]

    def forward(self, images, names, mask, epoch):
        bank = {c: self.prototype("VisA", c, images.device) for c in sorted(set(names))}
        text = torch.stack([bank[c] for c in names], 1)
        grids, refs, seg = self.visual(images, self.lambda_norm_sem > 0)
        norm = (torch.stack([normal_loss(x,y,mask) for x,y in zip(grids,refs)]).mean()
                if refs else seg.new_zeros((), dtype=torch.float32))
        return self.vision_text_fusion_gate_seg(seg, text), self.detection(grids,text,epoch), norm


def load_adapter(model, payload, protocol, tag):
    if (payload["arch"] != model.arch or payload["protocol"] != protocol or
            payload["epoch"] != TAGS[tag] or payload["ema"] is not tag.endswith("_ema") or
            payload["seed"] != protocol["seed"] or payload["source_dataset"] != "VisA"):
        raise ValueError("B3 checkpoint metadata mismatch")
    state = payload["state_dict"]
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    if params.keys() != state.keys() or any(
        state[n].shape != p.shape or state[n].dtype != p.dtype or not torch.isfinite(state[n]).all()
        for n,p in params.items()
    ):
        raise ValueError("B3 invalid adapter state")
    restore(model, state)
