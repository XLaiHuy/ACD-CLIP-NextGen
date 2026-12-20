"""Scenario B uses the pinned upstream checkout alongside nextgen_acd_clip."""
from pathlib import Path
import sys
import math
import torch
from torch import nn
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[2]))
from b2_upstream.model.adapter import ACDCLIP
from src import data
from src.modules.sink_safe_pruning import ScaleAdaptiveDualKernelDecoder

COUNTS = {"B-A": 6639628, "B-B": 2446860}
UPSTREAM = "2685a6633d5466ff0255733d799ab9ce7b65a59a"


def _scores_unused(module, args, kwargs):
    return args, dict(kwargs, need_weights=False)


class Folded(nn.Module):
    def __init__(self, adapter):
        super().__init__()
        self.blocks = adapter.conv_lora_blocks
        with torch.no_grad():
            for block, weight in zip(self.blocks, adapter.fusion_conv.weight[:, :, 0, 0].chunk(2, 1)):
                block.lora_B.copy_(block.lora_B @ weight.T)

    def forward(self, x):
        return self.blocks[0](x) + self.blocks[1](x)


def normal_loss(tokens, reference, mask):
    # B x patches x width. Any positive pixel excludes the whole patch.
    side = math.isqrt(tokens.shape[1])
    valid = F.adaptive_max_pool2d(mask.float(), side).flatten(1).eq(0)
    drift = 1 - F.cosine_similarity(tokens.float(), reference.detach().float(), dim=-1)
    return drift.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


def orthogonal(axis, correction):
    u = F.normalize(axis.float(), dim=-1)
    return correction - (u * correction).sum(-1, keepdim=True) * u


class ScenarioB(ACDCLIP):
    def __init__(self, clip, tokenize, arch):
        clip.requires_grad_(False).eval()
        for module in clip.modules():
            if isinstance(module, nn.MultiheadAttention):
                module.register_forward_pre_hook(_scores_unused, with_kwargs=True)
        super().__init__(clip, n_groups=2, image_adapt_weight=.2, text_adapt_weight=.2)
        self.arch, self.tokenize, self.img_size = arch, tokenize, 518
        self.calibration = nn.Parameter(torch.zeros(2, 2))
        self.axis = None
        if arch == "B-B":
            self.image_adapter["lora_adapters"] = nn.ModuleList(
                Folded(a) for a in self.image_adapter["lora_adapters"])
            self.axis = nn.Parameter(torch.zeros(2, 768))
        self.decoder = ScaleAdaptiveDualKernelDecoder(mid_sigma=1.15, bounded_gates=False)
        self.stationary = ScaleAdaptiveDualKernelDecoder(mid_sigma=1.15, bounded_gates=False)
        self.use_peer_centering, self.peer_mode = False, None
        self.cache = {}
        if self.count_trainable_parameters() != COUNTS[arch]:
            raise ValueError("Scenario B budget mismatch")

    def count_trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def train(self, mode=True):
        super().train(mode)
        self.clipmodel.eval()
        self.cache.clear()
        return self

    def set_keep_ratios(self, *ratios):
        if any(x != 1 for x in ratios):
            raise ValueError("Dense inference only")

    def prototype(self, ds, name, device):
        states = []
        for k in range(2):
            sentences = data.get_prompt_sentences(data.get_real_name(ds, name), k)
            levels = self.encode_text(self.tokenize(sentences).to(device))
            states.append(torch.stack([F.normalize(F.normalize(x.float(), dim=-1).mean(0), dim=0)
                                       for x in levels]))
        return torch.stack(states, -1)

    @torch.no_grad()
    def precache_dataset_prototypes(self, ds, device, class_names):
        self.cache = {c: self.prototype(ds, c, device) for c in class_names}

    def detection(self, grids, text, epoch):
        # grids are B,T,1024, text is stages,B,768,2
        if epoch >= 2:
            grids = [g.detach() for g in grids]
            text = text.detach()
        return self._calibrated_detection(grids, text)

    def _calibrated_detection(self, grids, text):
        """B-B projection and bounded direction, independent of gradient routing."""
        margins = []
        for i, grid in enumerate(grids):
            d = self.image_adapter["det_proj"][i](grid)
            d = self.image_adapter["det_layer_norms"][i](d)
            d = F.normalize(d.float(), dim=-1).mean(1)
            axis = text[i, ..., 1].float() - text[i, ..., 0].float()
            if self.axis is not None:
                v = orthogonal(axis, self.axis[i])
                direction = F.normalize(axis, dim=-1) + v / (1 + v.square().sum(-1, keepdim=True)).sqrt()
                axis = F.normalize(direction, dim=-1) * axis.norm(dim=-1, keepdim=True)
            scale, bias = self.calibration[i]
            margins.append(scale.exp() * (d * axis).sum(-1) + bias)
        return torch.stack(margins).mean(0)

    def visual(self, images, teacher, *, cls_tokens=None):
        enc = self.image_encoder
        x = enc.conv1(images).flatten(2).transpose(1, 2)
        cls = enc.class_embedding.to(x.dtype).expand(len(x), 1, -1)
        x = torch.cat((cls, x), 1) + enc.positional_embedding.to(x.dtype)
        x = enc.ln_pre(enc.patch_dropout(x)).transpose(0, 1)
        grids, refs, seg = [], [], []
        for j, block in enumerate(enc.transformer.resblocks, 1):
            x = block(x, attn_mask=None)[0]
            if teacher and j > 12:
                with torch.no_grad():
                    frozen = block(frozen, attn_mask=None)[0]
            if j not in self.image_levels:
                continue
            i = len(grids)
            if teacher:
                if i == 0:
                    frozen = x.detach()
                refs.append(frozen[1:].transpose(0, 1))
            if cls_tokens is not None:
                cls_tokens.append(x[0])
            t = x[1:]
            y = self.image_adapter["lora_adapters"][i](t)
            y = y * t.norm(dim=-1, keepdim=True) / y.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            v = self.image_adapter["m_i_w"][i](t, y)
            x = torch.cat((x[:1], v), 0)
            grids.append(v.transpose(0, 1))
            p = self.image_adapter["seg_proj"][i](grids[-1])
            seg.append(F.normalize(self.image_adapter["seg_layer_norms"][i](p), dim=-1))
        return grids, refs, torch.stack(seg)

    def forward(self, images, names, mask, epoch):
        bank = {c: self.prototype("VisA", c, images.device) for c in sorted(set(names))}
        text = torch.stack([bank[c] for c in names], 1)
        grids, refs, seg = self.visual(images, True)
        norm = torch.stack([normal_loss(x, y, mask) for x, y in zip(grids, refs)]).mean()
        return self.vision_text_fusion_gate_seg(seg, text), self.detection(grids, text, epoch), norm

    def forward_predict(self, images, *, dataset_name, class_names, test_mode, force_dense,
                        extra_decoder_modes=()):
        grids, _, seg = self.visual(images, False)
        text = torch.stack([self.cache[c] for c in class_names], 1)
        domain = "Industrial" if self.decoder.decoder_mode == "fixed_7x7" else "Medical"
        primary = self.vision_text_fusion_gate_seg(seg, text, test_mode=True, domain=domain)
        score = self.detection(grids, text, 20).sigmoid()
        if not extra_decoder_modes:
            return primary, score
        logits = []
        for i, v in enumerate(seg):
            w = self.image_adapter["vision_text_gate"][i](v.mean(1)).view(len(v), 2, 2).softmax(1)
            bank = (text.transpose(0, 1) * w.unsqueeze(2)).sum(1)
            logits.append(((10 * v) @ bank).transpose(1, 2).reshape(len(v), 2, 37, 37))
        return primary, score, {"stationary_multiscale": self.stationary(logits, img_size=518, test_mode=True)}


def weights(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def restore(model, state):
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if params.keys() != state.keys():
        raise ValueError("Adapter keys mismatch")
    for n, p in params.items():
        if state[n].shape != p.shape:
            raise ValueError(n)
        p.copy_(state[n])


@torch.no_grad()
def update_ema(model, shadow, epoch):
    if epoch < 8:
        return
    if not shadow:
        shadow.update(weights(model))
    else:
        for n, p in model.named_parameters():
            if p.requires_grad:
                shadow[n].lerp_(p, .005)
