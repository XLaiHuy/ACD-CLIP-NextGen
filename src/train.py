"""Full Zero-Data-Loss training loop (Curriculum + Zero-Origin FamilySafe + AMP + 4-View TTA Distill)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional progress bar fallback
    tqdm = None

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))

from src.clip_backbone import load_frozen_clip
from src.config import (
    native_bf16_supported, configure_cuda_precision,
    CLIP_SHA256,
    CROSS_INDUSTRIAL_DEV,
    DEFAULT_BG_CLUSTER_MODE,
    DEFAULT_KEEP_RATIOS,
    DEFAULT_N_BG_CLUSTERS,
    E_STAR_DEFAULT,
    IMG_SIZE,
    NUM_THREADS,
    PATCH_GRID,
    PRIMARY_SEED,
    SOURCE_DATASETS,
    TTA_START_EPOCH_DEFAULT,
    seed_everything,
)
from src.data import ZSADSourceTrainDataset, resolve_manifest_path
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules import (
    ZeroOriginFamilySafeAnchor,
    compute_tta_distillation_loss,
    det_patch_spatial_contrast_loss,
    det_stage_margin_cap_loss,
    get_curriculum_keep_ratios,
    get_dfg_beta_for_epoch,
    get_hybrid_alpha_for_epoch,
    get_protocops_alpha_for_epoch,
    hpa_dsr_v7_loss,
    inter_image_peak_ranking_loss,
    logit_calibrated_normal_peak_loss,
    patch_multi_similarity_hard_mining_loss,
    region_balanced_logit_bce_37,
)
from src.modules.pillar3_training import apply_tta_view

CHECKPOINT_SCHEMA_VERSION = 5


def _atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _atomic_write_text(text: str, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _src_code_sha256(src_dir: Path | None = None) -> str:
    root = src_dir or (NEXTGEN_ROOT / "src")
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(p.relative_to(root).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _seed_dataloader_worker(_worker_id: int) -> None:
    """Deterministically seed NumPy and Python RNGs inside DataLoader workers from PyTorch's per-worker seed."""
    worker_seed = int(torch.initial_seed()) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _b1_collate(items):
    # Full epochs drain the loader. The last returned batch per persistent
    # worker therefore gives the exact augmentation state for the next epoch.
    batch = torch.utils.data.default_collate(items)
    from types import SimpleNamespace
    batch["_worker_rng"] = SimpleNamespace(worker=torch.utils.data.get_worker_info().id,
                                           state=(random.getstate(), np.random.get_state(), torch.get_rng_state()))
    return batch


def _b1_worker_init(worker_id, states):
    py, np_state, cpu = states[worker_id]
    random.setstate(py)
    np.random.set_state(np_state)
    torch.set_rng_state(cpu)


def capture_rng_state(dl_gen: torch.Generator | None = None) -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    if dl_gen is not None:
        state["dataloader_generator"] = dl_gen.get_state()
    return state


def restore_rng_state(state: Mapping, dl_gen: torch.Generator | None = None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if dl_gen is not None and "dataloader_generator" in state:
        dl_gen.set_state(state["dataloader_generator"])


class BinaryFocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, smooth: float = 1e-5):
        super().__init__()
        self.gamma = float(gamma)
        self.smooth = float(smooth)

    def forward(self, probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Compute strictly in FP32 with additive log floor (avoids .clamp gradient zeroing)
        p = probs.float().permute(0, 2, 3, 1).reshape(-1, 2)
        y = target.reshape(-1).long()
        one_hot = F.one_hot(y, num_classes=2).float()
        if self.smooth > 0:
            one_hot = one_hot * (1.0 - self.smooth) + 0.5 * self.smooth
        pt = (p * one_hot).sum(dim=-1)
        loss = -((1.0 - pt).clamp_min(0.0) ** self.gamma) * torch.log(pt.clamp_min(0.0) + 1e-7)
        return loss.mean()


class BinaryDiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, pred_prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred_prob.float().reshape(pred_prob.shape[0], -1)
        t = target.float().reshape(target.shape[0], -1)
        inter = (p * t).sum(dim=1)
        denom = p.sum(dim=1) + t.sum(dim=1)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


class PosOnlyBinaryDiceLoss(nn.Module):
    """Dice computed strictly on anomalous images so normal scans never suffer smooth-1 dead gradients."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = float(smooth)

    def forward(
        self,
        pred_prob: torch.Tensor,
        target: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = pred_prob.float().reshape(pred_prob.shape[0], -1)
        t = target.float().reshape(target.shape[0], -1)
        gate_src = t if active_mask is None else active_mask.float().reshape(target.shape[0], -1)
        pos_img = gate_src.sum(dim=1) > 0.5
        if not bool(pos_img.any()):
            return p.sum() * 0.0
        p_pos = p[pos_img]
        t_pos = t[pos_img]
        inter = (p_pos * t_pos).sum(dim=1)
        denom = p_pos.sum(dim=1) + t_pos.sum(dim=1)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


def hard_background_patch_ranking_loss(
    seg_probs: torch.Tensor,
    mask: torch.Tensor,
    *,
    grid_side: int = PATCH_GRID,
    margin: float = 0.10,
    alpha: float = 2.0,
    beta: float = 40.0,
    base: float = 0.50,
) -> torch.Tensor:
    """Boundary-buffered Patch Multi-Similarity Hard-Mining Loss on patch grid (FP32)."""
    return patch_multi_similarity_hard_mining_loss(
        seg_probs,
        mask,
        grid_side=grid_side,
        margin=margin,
        alpha=alpha,
        beta=beta,
        base=base,
    )


class SquaredBinaryDiceLoss(nn.Module):
    """Milletari squared-denominator Dice loss (18x lower calibrated background distortion)."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, pred_prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred_prob.float().reshape(pred_prob.shape[0], -1)
        t = target.float().reshape(target.shape[0], -1)
        inter = (p * t).sum(dim=1)
        denom = p.square().sum(dim=1) + t.square().sum(dim=1)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


class SquaredPosOnlyBinaryDiceLoss(nn.Module):
    """Squared-denominator Dice computed strictly on anomalous images."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = float(smooth)

    def forward(
        self,
        pred_prob: torch.Tensor,
        target: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = pred_prob.float().reshape(pred_prob.shape[0], -1)
        t = target.float().reshape(target.shape[0], -1)
        gate_src = t if active_mask is None else active_mask.float().reshape(target.shape[0], -1)
        pos_img = gate_src.sum(dim=1) > 0.5
        if not bool(pos_img.any()):
            return p.sum() * 0.0
        p_pos = p[pos_img]
        t_pos = t[pos_img]
        inter = (p_pos * t_pos).sum(dim=1)
        denom = p_pos.square().sum(dim=1) + t_pos.square().sum(dim=1)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


def compute_segmentation_loss(
    seg_probs: torch.Tensor,
    mask: torch.Tensor,
    *,
    use_pos_only_dice: bool = True,
    use_squared_dice: bool = False,
    hybrid_squared_fg_dice: bool = False,
) -> torch.Tensor:
    """Focal + BG Dice + PosOnly FG Dice (linear, Milletari squared, or hybrid L1+squared FG)."""
    focal = BinaryFocalLoss()(seg_probs, mask)
    if hybrid_squared_fg_dice:
        dice_bg = 0.5 * BinaryDiceLoss(smooth=1.0)(seg_probs[:, 0], 1.0 - mask[:, 0])
        if use_pos_only_dice:
            dice_fg = (
                0.5 * PosOnlyBinaryDiceLoss(smooth=1.0)(seg_probs[:, 1], mask[:, 0])
                + 0.5 * SquaredPosOnlyBinaryDiceLoss(smooth=1.0)(seg_probs[:, 1], mask[:, 0])
            )
        else:
            dice_fg = (
                0.5 * BinaryDiceLoss(smooth=1.0)(seg_probs[:, 1], mask[:, 0])
                + 0.5 * SquaredBinaryDiceLoss(smooth=1.0)(seg_probs[:, 1], mask[:, 0])
            )
    elif use_squared_dice:
        dice_bg = SquaredBinaryDiceLoss(smooth=1.0)(seg_probs[:, 0], 1.0 - mask[:, 0])
        if use_pos_only_dice:
            dice_fg = SquaredPosOnlyBinaryDiceLoss(smooth=1.0)(seg_probs[:, 1], mask[:, 0])
        else:
            dice_fg = SquaredBinaryDiceLoss(smooth=1.0)(seg_probs[:, 1], mask[:, 0])
    else:
        dice_bg = BinaryDiceLoss(smooth=1.0)(seg_probs[:, 0], 1.0 - mask[:, 0])
        if use_pos_only_dice:
            dice_fg = PosOnlyBinaryDiceLoss(smooth=1.0)(seg_probs[:, 1], mask[:, 0])
        else:
            dice_fg = BinaryDiceLoss(smooth=1.0)(seg_probs[:, 1], mask[:, 0])
    return focal + dice_bg + dice_fg


def build_optimizer(
    model: SparseSubProtoCoPSACDCLIP,
    *,
    lr: float = 1e-3,
    text_lr: float | None = None,
    soft_prompt_lr: float = 5e-5,
    protocops_lr: float | None = None,
    text_align_lr: float | None = None,
    calib_lr: float | None = None,
    weight_decay: float = 1e-4,
) -> torch.optim.AdamW:
    """Partition adapter parameters into visual, calib, text_lora, soft_prompt, text_align, and ProtoCoPS groups."""
    t_lr = float(lr) * 0.5 if text_lr is None else float(text_lr)
    p_lr = 5e-5 if protocops_lr is None else float(protocops_lr)
    ta_lr = t_lr if text_align_lr is None else float(text_align_lr)
    c_lr = float(lr) if calib_lr is None else float(calib_lr)
    sp_lr = float(soft_prompt_lr)
    no_decay_prefixes = (
        "m_i_w.",
        "decoder.",
        "text_aligner.lns.",
        "vpr_gates.",
        "internal_text.m_t_w.",
        "internal_text.layer_norms.",
        "internal_text.soft_prompt.",
        "seg_prior_bias",
        "seg_logit_calib.",
        "det_logit_calib.",
        "det_tri_cls_calib.",
    )
    no_decay_substrings = (
        ".id_scale",
        "_layer_norms.",
        ".stage_ln.",
        ".gamma_w0",
        ".direction_logits",
        ".lora_B",
        ".lora_B_lin",
        ".lora_B_nl",
        ".bias_A_nl",
        "text_aligner.lora_Bs.",
        "lite_protocops.out_proj.weight",
        "group_embed",
        "state_embed",
        "boq_queries",
        ".base_gate",
        "dcs_raw_gamma",
        ".lat_ln.",
    )

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    calib_no_decay_params: list[nn.Parameter] = []
    tl_decay_params: list[nn.Parameter] = []
    tl_no_decay_params: list[nn.Parameter] = []
    soft_prompt_params: list[nn.Parameter] = []
    ta_decay_params: list[nn.Parameter] = []
    ta_no_decay_params: list[nn.Parameter] = []
    proto_decay_params: list[nn.Parameter] = []
    proto_no_decay_params: list[nn.Parameter] = []

    allow = set(model.adapter_parameter_names())
    for name, param in sorted(model.named_parameters(), key=lambda x: x[0]):
        if name not in allow:
            continue
        is_no_decay = (
            param.ndim < 2
            or name.endswith(".bias")
            or name.startswith(no_decay_prefixes)
            or any(sub in name for sub in no_decay_substrings)
        )
        if name.startswith("lite_protocops."):
            if is_no_decay:
                proto_no_decay_params.append(param)
            else:
                proto_decay_params.append(param)
        elif name.startswith("internal_text.soft_prompt."):
            soft_prompt_params.append(param)
        elif name.startswith("internal_text."):
            if is_no_decay:
                tl_no_decay_params.append(param)
            else:
                tl_decay_params.append(param)
        elif name.startswith("text_aligner."):
            if is_no_decay:
                ta_no_decay_params.append(param)
            else:
                ta_decay_params.append(param)
        elif name.startswith(("seg_logit_calib.", "det_logit_calib.", "det_tri_cls_calib.")):
            calib_no_decay_params.append(param)
        else:
            if is_no_decay:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    groups = [
        {"name": "decay", "params": decay_params, "lr": float(lr), "base_lr": float(lr), "weight_decay": float(weight_decay)},
        {"name": "no_decay", "params": no_decay_params, "lr": float(lr), "base_lr": float(lr), "weight_decay": 0.0},
        {"name": "calib_no_decay", "params": calib_no_decay_params, "lr": c_lr, "base_lr": c_lr, "weight_decay": 0.0},
        {"name": "text_lora_decay", "params": tl_decay_params, "lr": t_lr, "base_lr": t_lr, "weight_decay": float(weight_decay)},
        {"name": "text_lora_no_decay", "params": tl_no_decay_params, "lr": t_lr, "base_lr": t_lr, "weight_decay": 0.0},
        {"name": "soft_prompt", "params": soft_prompt_params, "lr": sp_lr, "base_lr": sp_lr, "constant_lr": sp_lr, "weight_decay": 0.0},
        {"name": "text_align_decay", "params": ta_decay_params, "lr": ta_lr, "base_lr": ta_lr, "weight_decay": float(weight_decay)},
        {"name": "text_align_no_decay", "params": ta_no_decay_params, "lr": ta_lr, "base_lr": ta_lr, "weight_decay": 0.0},
        {"name": "protocops_decay", "params": proto_decay_params, "lr": p_lr, "base_lr": p_lr, "weight_decay": float(weight_decay)},
        {"name": "protocops_no_decay", "params": proto_no_decay_params, "lr": p_lr, "base_lr": p_lr, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]])


def set_protocops_trainable(
    model: SparseSubProtoCoPSACDCLIP,
    optimizer: torch.optim.Optimizer,
    trainable: bool,
) -> None:
    """Freeze Lite-ProtoCoPS params & optimizer LR completely during alpha=0 warmup."""
    if model.lite_protocops is not None:
        for p in model.lite_protocops.parameters():
            p.requires_grad = bool(trainable)
    for group in optimizer.param_groups:
        name = group.get("name", "")
        if name.startswith("protocops_"):
            group["lr"] = float(group.get("base_lr", group["lr"])) if trainable else 0.0


def set_soft_prompt_trainable(
    model: SparseSubProtoCoPSACDCLIP,
    optimizer: torch.optim.Optimizer,
    trainable: bool,
) -> None:
    """Freeze SoftPromptLearner params while respecting decayed base_lr once unfrozen."""
    if model.internal_text is not None:
        for p in model.internal_text.soft_prompt.parameters():
            p.requires_grad = bool(trainable)
    for group in optimizer.param_groups:
        if group.get("name", "") == "soft_prompt":
            group["lr"] = float(group.get("base_lr", group.get("constant_lr", group["lr"]))) if trainable else 0.0


def compute_det_class_balance_weights(meta: list[dict]) -> torch.Tensor | None:
    """Compute inverse-prevalence binary CE weights [w_neg, w_pos] normalized to mean=1.0."""
    n_neg = sum(1 for r in meta if int(r["label"]) == 0)
    n_pos = sum(1 for r in meta if int(r["label"]) == 1)
    if n_neg <= 0 or n_pos <= 0:
        return None
    total = float(n_neg + n_pos)
    return torch.tensor([total / (2.0 * float(n_neg)), total / (2.0 * float(n_pos))], dtype=torch.float32)


def train_one_step(
    model: SparseSubProtoCoPSACDCLIP,
    batch: dict,
    dataset_name: str,
    optimizer: torch.optim.Optimizer,
    *,
    anchor: ZeroOriginFamilySafeAnchor | None = None,
    anchor_lambda: float = 0.002,
    lambda_kg: float = 0.01,
    lambda_k: float = 0.002,
    lambda_text_anchor: float = 0.12,
    use_tta_distill: bool = True,
    lambda_tta: float = 0.25,
    grad_clip_norm: float = 1.0,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    use_hpa_dsr: bool = False,
    hpa_dsr_lambda: float = 0.10,
    use_inter_pmax: bool = False,
    inter_pmax_lambda: float = 0.40,
    use_pos_only_dice: bool = True,
    use_squared_dice: bool = False,
    hybrid_squared_fg_dice: bool = False,
    lambda_bal_bce: float = 0.0,
    lambda_stage_seg: float = 0.0,
    stage_seg_clean: bool = False,
    lambda_stage_det: float = 0.0,
    use_logit_norm_cap: bool = False,
    logit_norm_cap_lambda: float = 0.15,
    logit_norm_cap_norm_cap: float = -3.0,
    logit_norm_cap_margin_cap: float = 4.5,
    logit_norm_cap_norm_weight: float = 0.15,
    logit_norm_cap_inter_margin: float = 3.0,
    logit_norm_cap_zero_offset: bool = False,
    logit_norm_cap_intra_auc: float = 0.0,
    logit_norm_cap_pos_margin_cap: float | None = None,
    logit_norm_cap_neg_margin_cap: float | None = None,
    logit_norm_cap_bg_pos_weight: float = 0.0,
    bal_bce_fg_weight: float = 0.5,
    bal_bce_any_fg: bool = False,
    lambda_det_margin_cap: float = 0.0,
    det_margin_cap: float = 5.0,
    lambda_det_patch_contrast: float = 0.0,
    det_label_smoothing: float = 0.0,
    det_ce_weight: torch.Tensor | None = None,
    max_family_radii: float | Mapping[str, float] | None = None,
) -> dict:
    """Execute one complete optimization step without retain_graph=True or eval/train folding churn."""
    if not model.training:
        model.train()
    device = next(model.parameters()).device
    images = batch["image"].to(device, non_blocking=(device.type == "cuda"))
    masks = batch["mask"].to(device, non_blocking=(device.type == "cuda"))
    labels = batch["label"].to(device, non_blocking=(device.type == "cuda")).long()
    class_names = list(batch["class_name"])

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=bool(use_amp), cache_enabled=False):
        out = model.forward_predict(
            images,
            dataset_name=dataset_name,
            class_names=class_names,
            test_mode=False,
            force_dense=False,
            return_aux=True,
        )
        loss_seg = compute_segmentation_loss(
            out["seg_out"],
            masks,
            use_pos_only_dice=bool(use_pos_only_dice),
            use_squared_dice=bool(use_squared_dice),
            hybrid_squared_fg_dice=bool(hybrid_squared_fg_dice),
        )
        ce_w = None if det_ce_weight is None else det_ce_weight.to(device=device, dtype=torch.float32)
        if getattr(model, "det_tri_evidence", False) and "det_head_logits" in out:
            loss_det_tri = F.cross_entropy(
                out["det_logits"].float(),
                labels,
                weight=ce_w,
                label_smoothing=float(det_label_smoothing),
            )
            loss_det_head = F.cross_entropy(
                out["det_head_logits"].float(),
                labels,
                weight=ce_w,
                label_smoothing=float(det_label_smoothing),
            )
            loss_det = 0.25 * loss_det_tri + 0.75 * loss_det_head
        elif getattr(model, "det_seg_peak_fusion", False) and "det_head_logits" in out:
            # Keep m_head statistically independent and zero-centered; never backprop CE through bounded m_seg_peak
            loss_det = F.cross_entropy(
                out["det_head_logits"].float(),
                labels,
                weight=ce_w,
                label_smoothing=float(det_label_smoothing),
            )
        else:
            loss_det = F.cross_entropy(
                out["det_logits"].float(),
                labels,
                weight=ce_w,
                label_smoothing=float(det_label_smoothing),
            )
        loss_hpa = (
            hpa_dsr_v7_loss(out["seg_out"], masks)
            if use_hpa_dsr
            else torch.zeros((), device=device, dtype=torch.float32)
        )
        loss_inter_pmax = (
            inter_image_peak_ranking_loss(out["seg_out"], masks, labels)
            if use_inter_pmax
            else torch.zeros((), device=device, dtype=torch.float32)
        )
        if use_logit_norm_cap and "seg_logits_37_mean" in out:
            loss_norm_cap = logit_calibrated_normal_peak_loss(
                out["seg_logits_37_mean"],
                masks,
                labels,
                norm_cap=float(logit_norm_cap_norm_cap),
                margin_cap=float(logit_norm_cap_margin_cap),
                norm_weight=float(logit_norm_cap_norm_weight),
                inter_margin=float(logit_norm_cap_inter_margin),
                zero_offset_peak=bool(logit_norm_cap_zero_offset),
                intra_auc_weight=float(logit_norm_cap_intra_auc),
                pos_margin_cap=logit_norm_cap_pos_margin_cap,
                neg_margin_cap=logit_norm_cap_neg_margin_cap,
                bg_pos_weight=float(logit_norm_cap_bg_pos_weight),
            )
        else:
            loss_norm_cap = torch.zeros((), device=device, dtype=torch.float32)
        loss_bal_bce = (
            region_balanced_logit_bce_37(
                out["seg_logits_37_mean"],
                masks,
                fg_weight=float(bal_bce_fg_weight),
                use_any_fg=bool(bal_bce_any_fg),
            )
            if float(lambda_bal_bce) > 0.0 and "seg_logits_37_mean" in out
            else torch.zeros((), device=device, dtype=torch.float32)
        )
        if float(lambda_stage_seg) > 0.0 and "stage_seg_logits" in out:
            if stage_seg_clean:
                st_seg_losses = [
                    compute_segmentation_loss(
                        F.softmax(
                            F.interpolate(s_g.float(), size=masks.shape[-2:], mode="bilinear", align_corners=False),
                            dim=1,
                        ),
                        masks,
                        use_pos_only_dice=bool(use_pos_only_dice),
                        use_squared_dice=bool(use_squared_dice),
                        hybrid_squared_fg_dice=bool(hybrid_squared_fg_dice),
                    )
                    for s_g in out["stage_seg_logits"]
                ]
            else:
                st_seg_losses = [
                    0.5
                    * region_balanced_logit_bce_37(
                        s_g,
                        masks,
                        fg_weight=float(bal_bce_fg_weight),
                        use_any_fg=bool(bal_bce_any_fg),
                    )
                    + 0.5
                    * logit_calibrated_normal_peak_loss(
                        s_g,
                        masks,
                        labels,
                        norm_cap=float(logit_norm_cap_norm_cap),
                        margin_cap=float(logit_norm_cap_margin_cap),
                        norm_weight=float(logit_norm_cap_norm_weight),
                        inter_margin=float(logit_norm_cap_inter_margin),
                        zero_offset_peak=bool(logit_norm_cap_zero_offset),
                        intra_auc_weight=0.0,
                        pos_margin_cap=logit_norm_cap_pos_margin_cap,
                        neg_margin_cap=logit_norm_cap_neg_margin_cap,
                        bg_pos_weight=float(logit_norm_cap_bg_pos_weight),
                    )
                    for s_g in out["stage_seg_logits"]
                ]
            loss_stage_seg = torch.stack(st_seg_losses, dim=0).mean()
        else:
            loss_stage_seg = torch.zeros((), device=device, dtype=torch.float32)
        if float(lambda_stage_det) > 0.0 and "stage_det_logits" in out:
            st_det_losses = [
                F.cross_entropy(d_g.float(), labels, weight=ce_w, label_smoothing=float(det_label_smoothing))
                for d_g in out["stage_det_logits"]
            ]
            loss_stage_det = torch.stack(st_det_losses, dim=0).mean()
        else:
            loss_stage_det = torch.zeros((), device=device, dtype=torch.float32)
        loss_det_margin_cap = (
            det_stage_margin_cap_loss(out["stage_det_logits"], margin_cap=float(det_margin_cap))
            if float(lambda_det_margin_cap) > 0.0 and "stage_det_logits" in out
            else torch.zeros((), device=device, dtype=torch.float32)
        )
        loss_det_patch_contrast = (
            det_patch_spatial_contrast_loss(
                out["stage_det_patch_margins"],
                masks,
                labels,
                out.get("stage_sink_masks"),
                grid_side=int(model.grid_side),
            )
            if float(lambda_det_patch_contrast) > 0.0 and out.get("stage_det_patch_margins")
            else torch.zeros((), device=device, dtype=torch.float32)
        )
        loss_text_anchor = out.get("l_text_anchor", torch.zeros((), device=device, dtype=torch.float32)).float()
        task_loss = (
            loss_seg
            + loss_det
            + float(hpa_dsr_lambda) * loss_hpa
            + float(inter_pmax_lambda) * loss_inter_pmax
            + float(logit_norm_cap_lambda) * loss_norm_cap
            + float(lambda_bal_bce) * loss_bal_bce
            + float(lambda_stage_seg) * loss_stage_seg
            + float(lambda_stage_det) * loss_stage_det
            + float(lambda_det_margin_cap) * loss_det_margin_cap
            + float(lambda_det_patch_contrast) * loss_det_patch_contrast
            + float(lambda_kg) * out["l_kg"].float()
            + float(lambda_k) * out["l_k"].float()
            + float(lambda_text_anchor) * loss_text_anchor
        )

    loss_tta = torch.zeros((), device=device, dtype=torch.float32)
    if use_tta_distill:
        # Compute 4-view dense TTA teacher in no_grad WITHOUT calling model.eval()/model.train()
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=bool(use_amp), cache_enabled=False):
            views = ("identity", "hflip", "vflip", "hvflip")
            t_seg_maps = []
            t_det_probs = []
            for v in views:
                v_seg, v_det_logits = model.forward_predict(
                    apply_tta_view(images, v),
                    dataset_name=dataset_name,
                    class_names=class_names,
                    test_mode=False,
                    force_dense=True,
                    return_aux=False,
                    precomputed_t0_batch=out.get("t0_batch"),
                )
                t_seg_maps.append(apply_tta_view(v_seg, v))
                t_det_probs.append(F.softmax(v_det_logits.float(), dim=1))
            teacher_seg = torch.stack(t_seg_maps, dim=0).mean(dim=0)
            teacher_det = torch.stack(t_det_probs, dim=0).mean(dim=0)

        loss_tta = compute_tta_distillation_loss(
            out["seg_out"],
            out["det_probs"],
            teacher_seg,
            teacher_det,
            masks,
        )
        task_loss = task_loss + float(lambda_tta) * loss_tta

    if not torch.isfinite(task_loss).all():
        optimizer.zero_grad(set_to_none=True)
        return {
            "skipped_nonfinite": True,
            "loss_seg": float("nan"),
            "loss_det": float("nan"),
            "loss_hpa": 0.0,
            "loss_inter_pmax": 0.0,
            "loss_bal_bce": 0.0,
            "loss_stage_seg": 0.0,
            "loss_stage_det": 0.0,
            "loss_det_margin_cap": 0.0,
            "loss_det_patch_contrast": 0.0,
            "loss_kg": 0.0,
            "loss_k": 0.0,
            "loss_text_anchor": 0.0,
            "loss_tta": 0.0,
            "task_loss": float("nan"),
            "max_effective_anchor_ratio": 0.0,
            "budget_report": {"rho": 0.0, "max_effective_ratio": 0.0, "families": {}},
        }

    named_trainable = [(n, p) for n, p in model.named_parameters()
                       if p.requires_grad and not n.startswith("private.")]

    if scaler is not None and scaler.is_enabled():
        scaler.scale(task_loss).backward()
        scaler.unscale_(optimizer)
    else:
        task_loss.backward()

    if "private_out" in out:
        model.private_optimizer.zero_grad(set_to_none=True)
        private_loss = compute_segmentation_loss(
            out["private_out"].float(), masks, use_pos_only_dice=use_pos_only_dice,
            use_squared_dice=use_squared_dice, hybrid_squared_fg_dice=hybrid_squared_fg_dice)
        private_loss.backward()
        if not torch.isfinite(private_loss):
            raise FloatingPointError("Nonfinite private loss")
        torch.nn.utils.clip_grad_norm_(model.private.parameters(), 1., error_if_nonfinite=True)

    # Unconditional finite-gradient guard across ALL precision paths (FP32, BF16, FP16+GradScaler)
    has_bad_grad = any(p.grad is not None and not torch.isfinite(p.grad).all() for _, p in named_trainable)
    if has_bad_grad:
        if scaler is not None and scaler.is_enabled():
            scaler.update()
        optimizer.zero_grad(set_to_none=True)
        return {
            "skipped_nonfinite": True,
            "loss_seg": float(loss_seg.item()),
            "loss_det": float(loss_det.item()),
            "loss_hpa": float(loss_hpa.item()),
            "loss_inter_pmax": float(loss_inter_pmax.item()),
            "loss_bal_bce": float(loss_bal_bce.item()),
            "loss_stage_seg": float(loss_stage_seg.item()),
            "loss_stage_det": float(loss_stage_det.item()),
            "loss_det_margin_cap": float(loss_det_margin_cap.item()),
            "loss_det_patch_contrast": float(loss_det_patch_contrast.item()),
            "loss_kg": float(out["l_kg"].item()),
            "loss_k": float(out["l_k"].item()),
            "loss_text_anchor": float(loss_text_anchor.item()),
            "loss_tta": float(loss_tta.item()),
            "task_loss": float(task_loss.item()),
            "max_effective_anchor_ratio": 0.0,
            "budget_report": {"rho": 0.0, "max_effective_ratio": 0.0, "families": {}},
        }

    if anchor is not None and anchor_lambda > 0.0:
        task_grads = {
            n: (None if p.grad is None else p.grad.detach().clone())
            for n, p in named_trainable
        }
        raw_anchor_grads = anchor.compute_raw_anchor_gradients(model)
        budget_report = anchor.apply_family_budget(
            model,
            task_gradients=task_grads,
            raw_anchor_gradients=raw_anchor_grads,
            anchor_lambda=anchor_lambda,
        )
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for _, p in named_trainable):
            if scaler is not None and scaler.is_enabled():
                scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
            optimizer.zero_grad(set_to_none=True)
            return {
                "skipped_nonfinite": True,
                "loss_seg": float(loss_seg.item()),
                "loss_det": float(loss_det.item()),
                "loss_hpa": float(loss_hpa.item()),
                "loss_inter_pmax": float(loss_inter_pmax.item()),
                "loss_bal_bce": float(loss_bal_bce.item()),
                "loss_stage_seg": float(loss_stage_seg.item()),
                "loss_stage_det": float(loss_stage_det.item()),
                "loss_det_margin_cap": float(loss_det_margin_cap.item()),
                "loss_det_patch_contrast": float(loss_det_patch_contrast.item()),
                "loss_kg": float(out["l_kg"].item()),
                "loss_k": float(out["l_k"].item()),
                "loss_text_anchor": float(loss_text_anchor.item()),
                "loss_tta": float(loss_tta.item()),
                "task_loss": float(task_loss.item()),
                "max_effective_anchor_ratio": 0.0,
                "budget_report": {"rho": 0.0, "max_effective_ratio": 0.0, "families": {}},
            }
    else:
        budget_report = {"rho": 0.0, "max_effective_ratio": 0.0, "families": {}}

    if grad_clip_norm > 0:
        proto_clip = [p for n, p in named_trainable if n.startswith("lite_protocops.") and p.grad is not None]
        text_clip = [
            p for n, p in named_trainable
            if n.startswith(("internal_text.", "text_aligner.")) and p.grad is not None
        ]
        calib_clip = [
            p for n, p in named_trainable
            if n.startswith("seg_logit_calib.") and p.grad is not None
        ]
        det_calib_clip = [
            p for n, p in named_trainable
            if n.startswith(("det_logit_calib.", "det_tri_cls_calib.")) and p.grad is not None
        ]
        routing_gate_clip = [
            p for n, p in named_trainable
            if (
                n.startswith(("attn_gateway.", "vpr_gates.", "decoder."))
                or n == "seg_prior_bias"
                or ".gamma_w0" in n
                or ".nl_raw_gate" in n
            )
            and p.grad is not None
        ]
        visual_clip = [
            p for n, p in named_trainable
            if not n.startswith(("lite_protocops.", "internal_text.", "text_aligner.", "attn_gateway.", "vpr_gates.", "decoder.", "seg_logit_calib.", "det_logit_calib.", "det_tri_cls_calib."))
            and n != "seg_prior_bias"
            and ".gamma_w0" not in n
            and ".nl_raw_gate" not in n
            and p.grad is not None
        ]
        for bucket in (visual_clip, text_clip, routing_gate_clip, calib_clip, det_calib_clip, proto_clip):
            if bucket:
                total_norm = nn.utils.clip_grad_norm_(bucket, grad_clip_norm)
                if not torch.isfinite(torch.as_tensor(total_norm)).all():
                    if scaler is not None and scaler.is_enabled():
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    return {
                        "skipped_nonfinite": True,
                        "loss_seg": float(loss_seg.item()),
                        "loss_det": float(loss_det.item()),
                        "loss_hpa": float(loss_hpa.item()),
                        "loss_inter_pmax": float(loss_inter_pmax.item()),
                        "loss_bal_bce": float(loss_bal_bce.item()),
                        "loss_stage_seg": float(loss_stage_seg.item()),
                        "loss_stage_det": float(loss_stage_det.item()),
                        "loss_det_margin_cap": float(loss_det_margin_cap.item()),
                        "loss_det_patch_contrast": float(loss_det_patch_contrast.item()),
                        "loss_kg": float(out["l_kg"].item()),
                        "loss_k": float(out["l_k"].item()),
                        "loss_text_anchor": float(loss_text_anchor.item()),
                        "loss_tta": float(loss_tta.item()),
                        "task_loss": float(task_loss.item()),
                        "max_effective_anchor_ratio": 0.0,
                        "budget_report": {"rho": 0.0, "max_effective_ratio": 0.0, "families": {}},
                    }

    if scaler is not None and scaler.is_enabled():
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    if "private_out" in out:
        model.private_optimizer.step()
    if anchor is not None and max_family_radii is not None:
        anchor.project_family_ball(model, max_family_radii)

    return {
        "skipped_nonfinite": False,
        "calibration_grad_norms": {
            name: param.grad.detach().float().norm()
            for name, param in named_trainable
            if name.startswith(("seg_logit_calib.", "det_logit_calib.")) and param.grad is not None
        },
        "loss_seg": float(loss_seg.item()),
        "loss_det": float(loss_det.item()),
        "loss_hpa": float(loss_hpa.item()),
        "loss_inter_pmax": float(loss_inter_pmax.item()),
        "loss_bal_bce": float(loss_bal_bce.item()),
        "loss_stage_seg": float(loss_stage_seg.item()),
        "loss_stage_det": float(loss_stage_det.item()),
        "loss_det_margin_cap": float(loss_det_margin_cap.item()),
        "loss_det_patch_contrast": float(loss_det_patch_contrast.item()),
        "loss_kg": float(out["l_kg"].item()),
        "loss_k": float(out["l_k"].item()),
        "loss_text_anchor": float(loss_text_anchor.item()),
        "loss_tta": float(loss_tta.item()),
        "task_loss": float(task_loss.item()),
        "max_effective_anchor_ratio": float(budget_report["max_effective_ratio"]),
        "budget_report": budget_report,
    }


def _parse_pruning_layers(val: str | None) -> tuple[int, int] | None:
    if val is None or not val.strip():
        return None
    parts = [int(x.strip()) for x in val.split(",") if x.strip()]
    if len(parts) != 2:
        raise ValueError(f"--pruning_layers expects two comma-separated integers, got {val!r}")
    return (parts[0], parts[1])


def _parse_keep_ratios(val: str) -> tuple[float, float]:
    parts = [float(x.strip()) for x in val.split(",") if x.strip()]
    if len(parts) != 2:
        raise ValueError(f"--keep_ratios_eval expects two floats, got {val!r}")
    return (parts[0], parts[1])


def _parse_gamma_w0_inits(val: str | None) -> tuple[float, ...] | None:
    if val is None or not val.strip():
        return None
    parts = [float(x.strip()) for x in val.split(",") if x.strip()]
    return tuple(parts) if parts else None


def _parse_scalar_or_tuple_float(val: str | float | tuple | list | None) -> float | tuple[float, ...] | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, (tuple, list)):
        return tuple(float(x) for x in val)
    s = str(val).strip()
    if not s:
        return None
    parts = [float(x.strip()) for x in s.split(",") if x.strip()]
    if len(parts) == 1:
        return float(parts[0])
    return tuple(parts) if parts else None


def _parse_int_levels(val: str | None) -> tuple[int, ...] | None:
    if val is None or not val.strip():
        return None
    parts = [int(x.strip()) for x in val.split(",") if x.strip()]
    return tuple(parts) if parts else None


def resolve_epoch_keep_ratios(
    epoch: int,
    *,
    keep_schedule: str = "curriculum",
    keep_ratios_eval: tuple[float, float] = DEFAULT_KEEP_RATIOS,
) -> tuple[float, float]:
    """Resolve training sparsity ratios at a 1-based epoch for ablation isolation."""
    if keep_schedule == "fixed_eval":
        return (float(keep_ratios_eval[0]), float(keep_ratios_eval[1]))
    if keep_schedule == "curriculum":
        return get_curriculum_keep_ratios(epoch, target_ratios=keep_ratios_eval)
    raise ValueError(f"Unsupported keep_schedule: {keep_schedule!r}")


def validate_resume_contract(
    resume_payload: dict,
    *,
    dataset: str,
    seed: int,
    arm_name: str,
    code_sha: str,
    manifest_sha: str,
    arch_cfg: dict,
    keep_schedule: str,
    use_amp: bool,
    amp_dtype: str,
    use_tta_distill: bool = True,
    tta_start_epoch: int | None = None,
    use_hpa_dsr: bool = False,
    use_inter_pmax: bool | None = None,
    inter_pmax_lambda: float | None = None,
    lambda_text_anchor: float | None = None,
    anchor_mode: str = "epoch2",
    anchor_keep_lora_b_zero: bool | None = None,
    anchor_calib: bool | None = None,
    det_class_balance: bool | None = None,
    allow_code_drift: bool = False,
) -> None:
    """Strictly verify full scientific identity of resume checkpoint before loading states."""
    if int(resume_payload.get("schema_version", 0)) != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema_version: {resume_payload.get('schema_version')}")
    if resume_payload.get("source_dataset") != dataset:
        raise ValueError(f"Resume dataset mismatch: {resume_payload.get('source_dataset')} != {dataset}")
    if resume_payload.get("backbone_sha256") != CLIP_SHA256:
        raise ValueError("Resume CLIP backbone_sha256 mismatch")
    if int(resume_payload.get("seed", -1)) != int(seed):
        raise ValueError("Resume seed mismatch")
    if "optimizer_state_dict" not in resume_payload or "scheduler_state_dict" not in resume_payload:
        raise ValueError(
            "Checkpoint is inference-only (missing optimizer/scheduler state); pass resume_latest.pth to --resume."
        )
    if str(resume_payload.get("arm_name")) != str(arm_name):
        raise ValueError(f"Resume arm_name mismatch: {resume_payload.get('arm_name')} != {arm_name}")
    if str(resume_payload.get("manifest_sha256")) != str(manifest_sha):
        raise ValueError("Resume manifest_sha256 mismatch (source data changed)")
    if not allow_code_drift and str(resume_payload.get("code_sha256")) != str(code_sha):
        raise ValueError("Resume code_sha256 mismatch (pass --allow_code_drift only for deliberate warm-start)")

    norm_ckpt_pl = None if resume_payload.get("pruning_layers") is None else tuple(int(x) for x in resume_payload["pruning_layers"])
    norm_cur_pl = None if arch_cfg.get("pruning_layers") is None else tuple(int(x) for x in arch_cfg["pruning_layers"])
    if norm_ckpt_pl != norm_cur_pl:
        raise ValueError(f"Resume pruning_layers mismatch: {norm_ckpt_pl} != {norm_cur_pl}")

    ckpt_kr = resume_payload.get("keep_ratios_eval")
    cur_kr = arch_cfg.get("keep_ratios_eval")
    if ckpt_kr is None or cur_kr is None:
        raise ValueError(f"Resume keep_ratios_eval mismatch: {ckpt_kr!r} != {cur_kr!r}")
    norm_ckpt_kr = tuple(round(float(x), 6) for x in ckpt_kr)
    norm_cur_kr = tuple(round(float(x), 6) for x in cur_kr)
    if norm_ckpt_kr != norm_cur_kr:
        raise ValueError(f"Resume keep_ratios_eval mismatch: {norm_ckpt_kr!r} != {norm_cur_kr!r}")

    checks = (
        ("n_groups", arch_cfg["n_groups"]),
        ("decoder_mode", arch_cfg["decoder_mode"]),
        ("propagate_merged_bg", bool(arch_cfg["propagate_merged_bg"])),
        ("n_bg_clusters", int(arch_cfg["n_bg_clusters"])),
        ("t0_mode", arch_cfg["t0_mode"]),
        ("use_protocops", bool(arch_cfg["use_protocops"])),
        ("keep_schedule", str(keep_schedule)),
        ("use_tta_distill", bool(use_tta_distill)),
        ("use_hpa_dsr", bool(use_hpa_dsr)),
        ("amp", bool(use_amp)),
        ("amp_dtype", str(amp_dtype)),
    )
    for field, cur_val in checks:
        if field not in resume_payload or resume_payload[field] != cur_val:
            raise ValueError(f"Resume {field} mismatch: {resume_payload.get(field)!r} != {cur_val!r}")
    if "boq_num_queries" in arch_cfg:
        if "boq_num_queries" not in resume_payload or int(resume_payload["boq_num_queries"]) != int(arch_cfg["boq_num_queries"]):
            raise ValueError(
                f"Resume boq_num_queries mismatch: {resume_payload.get('boq_num_queries')!r} != {arch_cfg['boq_num_queries']!r}"
            )
    if "text_mode" in arch_cfg:
        if "text_mode" not in resume_payload or str(resume_payload["text_mode"]) != str(arch_cfg["text_mode"]):
            raise ValueError(
                f"Resume text_mode mismatch: {resume_payload.get('text_mode')!r} != {arch_cfg['text_mode']!r}"
            )
    if "use_vlad" in arch_cfg:
        if "use_vlad" not in resume_payload or bool(resume_payload["use_vlad"]) != bool(arch_cfg["use_vlad"]):
            raise ValueError(
                f"Resume use_vlad mismatch: {resume_payload.get('use_vlad')!r} != {arch_cfg['use_vlad']!r}"
            )
    if "anchor_mode" in resume_payload and str(resume_payload["anchor_mode"]) != str(anchor_mode):
        raise ValueError(
            f"Resume anchor_mode mismatch: {resume_payload.get('anchor_mode')!r} != {anchor_mode!r}"
        )
    if anchor_keep_lora_b_zero is not None and "anchor_keep_lora_b_zero" in resume_payload:
        if bool(resume_payload["anchor_keep_lora_b_zero"]) != bool(anchor_keep_lora_b_zero):
            raise ValueError(
                f"Resume anchor_keep_lora_b_zero mismatch: {resume_payload.get('anchor_keep_lora_b_zero')!r} != {anchor_keep_lora_b_zero!r}"
            )
    if anchor_calib is not None and "anchor_calib" in resume_payload:
        if bool(resume_payload["anchor_calib"]) != bool(anchor_calib):
            raise ValueError(
                f"Resume anchor_calib mismatch: {resume_payload.get('anchor_calib')!r} != {anchor_calib!r}"
            )
    if det_class_balance is not None and "det_class_balance" in resume_payload:
        if bool(resume_payload["det_class_balance"]) != bool(det_class_balance):
            raise ValueError(
                f"Resume det_class_balance mismatch: {resume_payload.get('det_class_balance')!r} != {det_class_balance!r}"
            )
    if use_inter_pmax is not None and "use_inter_pmax" in resume_payload:
        if bool(resume_payload["use_inter_pmax"]) != bool(use_inter_pmax):
            raise ValueError(
                f"Resume use_inter_pmax mismatch: {resume_payload.get('use_inter_pmax')!r} != {use_inter_pmax!r}"
            )
    if inter_pmax_lambda is not None and "inter_pmax_lambda" in resume_payload:
        if abs(float(resume_payload["inter_pmax_lambda"]) - float(inter_pmax_lambda)) > 1e-6:
            raise ValueError(
                f"Resume inter_pmax_lambda mismatch: {resume_payload.get('inter_pmax_lambda')!r} != {inter_pmax_lambda!r}"
            )
    if lambda_text_anchor is not None and "lambda_text_anchor" in resume_payload:
        if abs(float(resume_payload["lambda_text_anchor"]) - float(lambda_text_anchor)) > 1e-6:
            raise ValueError(
                f"Resume lambda_text_anchor mismatch: {resume_payload.get('lambda_text_anchor')!r} != {lambda_text_anchor!r}"
            )
    if tta_start_epoch is not None:
        if "tta_start_epoch" not in resume_payload or int(resume_payload["tta_start_epoch"]) != int(tta_start_epoch):
            raise ValueError(
                f"Resume tta_start_epoch mismatch: {resume_payload.get('tta_start_epoch')!r} != {tta_start_epoch!r}"
            )
    for extra_field, cast_fn in (
        ("arch_version", str),
        ("bg_cluster_mode", str),
        ("mask_sinks_in_sparse_attn", bool),
        ("shuffle_protocops_delta", bool),
        ("boq_dim", int),
        ("max_sinks", int),
        ("det_topk", int),
        ("dw_lora_rank", int),
        ("dw_groups", int),
        ("dw_use_silu", bool),
        ("dw_use_bias", bool),
        ("dw_use_id", bool),
        ("stage_ln_clip_last_only", bool),
        ("post_ln_head_mode", bool),
        ("use_cosine_qk", bool),
        ("decoder_bounded_gates", bool),
        ("prob_space_smoothing", bool),
        ("unit_axis_seg_head", bool),
        ("ortho_seg_diff", bool),
        ("use_seg_prior_bias", bool),
        ("smooth_dw_gate", bool),
        ("seg_stage2_post_ln", bool),
        ("text_stage_uniform", bool),
        ("use_vv_seg", bool),
        ("vv_mode", str),
        ("use_dcs", bool),
        ("text_anchor_mode", str),
        ("proto_dim", int),
        ("head_rank", int),
        ("head_nl_rank", int),
        ("det_nl_rank", int),
        ("text_mode", str),
        ("soft_prompt_ctx_len", int),
        ("text_lora_rank", int),
        ("shared_simplex", bool),
        ("q_bias", bool),
        ("use_vlad", bool),
        ("text_align_rank", int),
        ("attn_dim", int),
        ("scan_dim", int),
        ("key_rank", int),
        ("blur_in_train", bool),
        ("center_qk_keys", bool),
        ("norm_before_dfg_fusion", bool),
        ("text_anchor_hinge_diff", bool),
        ("seg_calib_threshold_centered", bool),
        ("unit_axis_det_head", bool),
        ("ortho_det_diff", bool),
    ):
        if extra_field in arch_cfg:
            if extra_field not in resume_payload or cast_fn(resume_payload[extra_field]) != cast_fn(arch_cfg[extra_field]):
                raise ValueError(
                    f"Resume {extra_field} mismatch: {resume_payload.get(extra_field)!r} != {arch_cfg[extra_field]!r}"
                )
    for lvl_field in ("image_levels", "text_levels"):
        if lvl_field in arch_cfg and lvl_field in resume_payload:
            if [int(x) for x in resume_payload[lvl_field]] != [int(x) for x in arch_cfg[lvl_field]]:
                raise ValueError(f"Resume {lvl_field} mismatch: {resume_payload.get(lvl_field)!r} != {arch_cfg[lvl_field]!r}")
    for float_field in (
        "sink_ratio_threshold",
        "sink_neighbor_ratio",
        "det_logit_scale",
        "attn_tau",
        "text_adapt_weight",
        "dw_lora_alpha",
        "dw_trust_mu",
        "dw_max_w",
        "head_nl_negative_slope",
        "nl_gate_max",
        "text_cone_margin",
        "hybrid_alpha_max",
        "text_trust_mu",
        "text_max_w",
        "text_gram_weight",
        "unit_axis_eps_delta",
        "det_calib_init_scale",
        "det_calib_max_scale",
        "det_calib_min_bias",
        "det_calib_max_bias",
        "det_gem_beta_max",
        "det_gem_beta_shift",
    ):
        if float_field in arch_cfg:
            if float_field not in resume_payload:
                raise ValueError(f"Resume {float_field} mismatch: None != {arch_cfg[float_field]!r}")
            ckpt_fv = resume_payload[float_field]
            cur_fv = arch_cfg[float_field]
            if (ckpt_fv is None) != (cur_fv is None) or (
                ckpt_fv is not None and abs(float(ckpt_fv) - float(cur_fv)) > 1e-6
            ):
                raise ValueError(f"Resume {float_field} mismatch: {ckpt_fv!r} != {cur_fv!r}")
    if "decoder_mid_kernel" in arch_cfg and "decoder_mid_kernel" in resume_payload:
        if int(resume_payload["decoder_mid_kernel"]) != int(arch_cfg["decoder_mid_kernel"]):
            raise ValueError(
                f"Resume decoder_mid_kernel mismatch: {resume_payload.get('decoder_mid_kernel')!r} != {arch_cfg['decoder_mid_kernel']!r}"
            )
    for opt_float_field in (
        "decoder_mid_sigma",
        "seg_calib_init_scale",
        "seg_calib_max_scale",
        "seg_calib_min_bias",
        "seg_calib_max_bias",
    ):
        if opt_float_field in arch_cfg and opt_float_field in resume_payload:
            ckpt_fv = resume_payload[opt_float_field]
            cur_fv = arch_cfg[opt_float_field]
            if (ckpt_fv is None) != (cur_fv is None) or (
                ckpt_fv is not None and abs(float(ckpt_fv) - float(cur_fv)) > 1e-6
            ):
                raise ValueError(f"Resume {opt_float_field} mismatch: {ckpt_fv!r} != {cur_fv!r}")
    for opt_sb_field in ("seg_calib_init_bias", "det_calib_init_bias"):
        if opt_sb_field in arch_cfg and opt_sb_field in resume_payload:
            ckpt_sb = _parse_scalar_or_tuple_float(resume_payload[opt_sb_field])
            cur_sb = _parse_scalar_or_tuple_float(arch_cfg[opt_sb_field])
            if isinstance(ckpt_sb, tuple) != isinstance(cur_sb, tuple):
                raise ValueError(f"Resume {opt_sb_field} mismatch: {resume_payload[opt_sb_field]!r} != {arch_cfg[opt_sb_field]!r}")
            if isinstance(cur_sb, tuple):
                if [round(x, 6) for x in ckpt_sb] != [round(x, 6) for x in cur_sb]:
                    raise ValueError(f"Resume {opt_sb_field} mismatch: {ckpt_sb!r} != {cur_sb!r}")
            elif (ckpt_sb is None) != (cur_sb is None) or (ckpt_sb is not None and abs(float(ckpt_sb) - float(cur_sb)) > 1e-6):
                raise ValueError(f"Resume {opt_sb_field} mismatch: {ckpt_sb!r} != {cur_sb!r}")
    for opt_list_field in ("seg_gamma_w0_mins", "det_gamma_w0_mins", "seg_gamma_w0_maxs", "det_gamma_w0_maxs", "det_tri_weights"):
        if opt_list_field in arch_cfg and opt_list_field in resume_payload:
            ckpt_raw = resume_payload[opt_list_field]
            cur_raw = arch_cfg[opt_list_field]
            if (ckpt_raw is None) != (cur_raw is None):
                raise ValueError(f"Resume {opt_list_field} mismatch: {ckpt_raw!r} != {cur_raw!r}")
            if ckpt_raw is not None and [round(float(x), 6) for x in ckpt_raw] != [round(float(x), 6) for x in cur_raw]:
                raise ValueError(f"Resume {opt_list_field} mismatch: {ckpt_raw!r} != {cur_raw!r}")
    for opt_v92_field, cast_fn in (
        ("det_nl_act", str),
        ("seg_nl_act", str),
        ("smooth_head_gamma_w0", bool),
        ("zero_head_ln_bias", bool),
        ("smooth_calib_bounds", bool),
        ("train_blur_fine_only", bool),
        ("det_gem_on_seg", bool),
        ("det_calib_threshold_centered", bool),
        ("det_tri_evidence", bool),
        ("head_nl_dropout", float),
        ("head_nl_alpha", float),
        ("det_nl_alpha", float),
        ("seg_calib_min_scale", float),
        ("det_calib_min_scale", float),
        ("det_seg_attn_tau", float),
        ("det_seg_peak_fusion", bool),
        ("det_seg_peak_weight", float),
        ("det_seg_peak_center", float),
        ("det_seg_peak_scale", float),
        ("use_peer_centering", bool),
        ("peer_centering_weight", float),
        ("peer_topk", int),
        ("peer_excl_radius", int),
        ("peer_sim_thresh", float),
        ("peer_sim_temp", float),
        ("nl_gate_init", float),
        ("peer_mode", str),
    ):
        if opt_v92_field in arch_cfg and opt_v92_field in resume_payload:
            ckpt_v = resume_payload[opt_v92_field]
            cur_v = arch_cfg[opt_v92_field]
            if cast_fn is float:
                if abs(float(ckpt_v) - float(cur_v)) > 1e-6:
                    raise ValueError(f"Resume {opt_v92_field} mismatch: {ckpt_v!r} != {cur_v!r}")
            elif cast_fn(ckpt_v) != cast_fn(cur_v):
                raise ValueError(f"Resume {opt_v92_field} mismatch: {ckpt_v!r} != {cur_v!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train v9.2-GroundedDualOrtho SparseSub-ProtoCoPS-ACD-CLIP (Zero-Data-Loss Source).")
    parser.add_argument("--dataset", type=str, default="VisA", choices=list(SOURCE_DATASETS))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--text_lr", type=float, default=1.5e-4)
    parser.add_argument("--soft_prompt_lr", type=float, default=5e-5)
    parser.add_argument("--protocops_lr", type=float, default=5e-5)
    parser.add_argument("--text_align_lr", type=float, default=None)
    parser.add_argument("--lr_gamma", type=float, default=0.85)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=PRIMARY_SEED)
    parser.add_argument("--save_path", type=Path, default=NEXTGEN_ROOT / "outputs" / "checkpoints" / "visa_run")
    parser.add_argument("--arm_name", type=str, default="A5_full")
    parser.add_argument("--n_groups", type=int, default=3, choices=[2, 3, 4, 6])
    parser.add_argument("--use_vv_seg", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--vv_mode", type=str, default="hybrid19", choices=["hybrid19", "dual19", "dual13", "tap"])
    parser.add_argument("--image_levels", type=str, default=None)
    parser.add_argument("--text_levels", type=str, default=None)
    parser.add_argument("--dw_lora_rank", type=int, default=16)
    parser.add_argument("--dw_lora_alpha", type=float, default=1.0)
    parser.add_argument("--dw_trust_mu", type=float, default=2.5)
    parser.add_argument("--dw_max_w", type=float, default=0.50)
    parser.add_argument("--smooth_dw_gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dw_use_silu", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dw_use_bias", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dw_use_id", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--head_nl_rank", type=int, default=128)
    parser.add_argument("--head_nl_alpha", type=float, default=128.0)
    parser.add_argument("--head_nl_negative_slope", type=float, default=0.1)
    parser.add_argument("--det_nl_rank", type=int, default=64)
    parser.add_argument("--det_nl_alpha", type=float, default=64.0)
    parser.add_argument("--seg_nl_act", type=str, default="leaky_relu", choices=["leaky_relu", "tanh"])
    parser.add_argument("--det_nl_act", type=str, default="leaky_relu", choices=["leaky_relu", "tanh"])
    parser.add_argument("--head_nl_dropout", type=float, default=0.0)
    parser.add_argument("--zero_head_ln_bias", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--smooth_head_gamma_w0", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stage_ln_clip_last_only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gamma_w0_inits", type=str, default=None)
    parser.add_argument("--seg_gamma_w0_inits", type=str, default=None)
    parser.add_argument("--det_gamma_w0_inits", type=str, default=None)
    parser.add_argument("--seg_gamma_w0_mins", type=str, default=None)
    parser.add_argument("--det_gamma_w0_mins", type=str, default=None)
    parser.add_argument("--seg_gamma_w0_maxs", type=str, default=None)
    parser.add_argument("--det_gamma_w0_maxs", type=str, default=None)
    parser.add_argument("--post_ln_head_mode", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seg_stage2_post_ln", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--nl_gate_max", type=float, default=0.45)
    parser.add_argument("--nl_gate_init", type=float, default=-1.1)
    parser.add_argument("--text_mode", type=str, default="internal_lora_softprompt", choices=["internal_lora_softprompt", "cached_stage_align"])
    parser.add_argument("--text_lora_rank", type=int, default=16)
    parser.add_argument("--text_adapt_weight", type=float, default=0.20)
    parser.add_argument("--text_trust_mu", type=float, default=2.5)
    parser.add_argument("--text_max_w", type=float, default=0.35)
    parser.add_argument("--soft_prompt_ctx_len", type=int, default=4)
    parser.add_argument("--text_anchor_mode", type=str, default="carrier_diff", choices=["carrier_diff", "legacy"])
    parser.add_argument("--text_anchor_hinge_diff", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--text_cone_margin", type=float, default=0.78)
    parser.add_argument("--text_gram_weight", type=float, default=0.50)
    parser.add_argument("--text_stage_uniform", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hybrid_alpha_max", type=float, default=0.20)
    parser.add_argument("--attn_dim", type=int, default=64)
    parser.add_argument("--scan_dim", type=int, default=32)
    parser.add_argument("--key_rank", type=int, default=32)
    parser.add_argument("--attn_tau", type=float, default=0.80)
    parser.add_argument("--use_dcs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shared_simplex", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--q_bias", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use_cosine_qk", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--center_qk_keys", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--norm_before_dfg_fusion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pruning_layers", type=str, default=None)
    parser.add_argument("--keep_schedule", type=str, default="fixed_eval", choices=["curriculum", "fixed_eval"])
    parser.add_argument("--keep_ratios_eval", type=str, default=f"{DEFAULT_KEEP_RATIOS[0]:.2f},{DEFAULT_KEEP_RATIOS[1]:.2f}")
    parser.add_argument("--decoder_mode", type=str, default="stationary_multiscale")
    parser.add_argument("--blur_in_train", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--prob_space_smoothing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--decoder_bounded_gates", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--decoder_mid_kernel", type=int, default=5)
    parser.add_argument("--decoder_mid_sigma", type=float, default=0.9)
    parser.add_argument("--train_blur_fine_only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--unit_axis_seg_head", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ortho_seg_diff", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_seg_prior_bias", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--unit_axis_eps_delta", type=float, default=0.15)
    parser.add_argument("--smooth_calib_bounds", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seg_calib_init_scale", type=float, default=10.0)
    parser.add_argument("--seg_calib_init_bias", type=str, default="0.25,0.25,0.35")
    parser.add_argument("--seg_calib_min_scale", type=float, default=1.0)
    parser.add_argument("--seg_calib_max_scale", type=float, default=20.0)
    parser.add_argument("--seg_calib_min_bias", type=float, default=-0.30)
    parser.add_argument("--seg_calib_max_bias", type=float, default=0.75)
    parser.add_argument("--seg_calib_threshold_centered", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--calib_lr", type=float, default=3e-3)
    parser.add_argument("--unit_axis_det_head", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ortho_det_diff", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--det_calib_init_scale", type=float, default=4.5)
    parser.add_argument("--det_calib_init_bias", type=str, default="0.0")
    parser.add_argument("--det_calib_min_scale", type=float, default=1.0)
    parser.add_argument("--det_calib_max_scale", type=float, default=10.0)
    parser.add_argument("--det_calib_min_bias", type=float, default=-3.0)
    parser.add_argument("--det_calib_max_bias", type=float, default=3.0)
    parser.add_argument("--det_calib_threshold_centered", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--det_gem_beta_max", type=float, default=0.50)
    parser.add_argument("--det_gem_beta_shift", type=float, default=1.5)
    parser.add_argument("--det_seg_attn_tau", type=float, default=0.0)
    parser.add_argument("--det_gem_on_seg", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--det_tri_evidence", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--det_tri_weights", type=str, default="0.35,0.35,0.30")
    parser.add_argument("--det_seg_peak_fusion", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--det_seg_peak_weight", type=float, default=0.35)
    parser.add_argument("--det_seg_peak_center", type=float, default=0.5)
    parser.add_argument("--det_seg_peak_scale", type=float, default=3.0)
    parser.add_argument("--use_peer_centering", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--peer_centering_weight", type=float, default=0.50)
    parser.add_argument("--peer_topk", type=int, default=16)
    parser.add_argument("--peer_excl_radius", type=int, default=6)
    parser.add_argument("--peer_sim_thresh", type=float, default=0.80)
    parser.add_argument("--peer_sim_temp", type=float, default=0.05)
    parser.add_argument("--peer_mode", type=str, default="mean", choices=["mean", "q25_norm_gate"])
    parser.add_argument("--det_label_smoothing", type=float, default=0.05)
    parser.add_argument("--det_class_balance", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--propagate_merged_bg", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n_bg_clusters", type=int, default=DEFAULT_N_BG_CLUSTERS, choices=[1, 4])
    parser.add_argument("--bg_cluster_mode", type=str, default=DEFAULT_BG_CLUSTER_MODE, choices=["spherical_kmeans", "quadrant"])
    parser.add_argument("--t0_mode", type=str, default="clip_proj", choices=["clip_proj", "raw_eos_ln"])
    parser.add_argument("--use_protocops", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--proto_dim", type=int, default=16)
    parser.add_argument("--boq_num_queries", type=int, default=0)
    parser.add_argument("--shuffle_protocops_delta", action="store_true")
    parser.add_argument("--mask_sinks_in_sparse_attn", action="store_true")
    parser.add_argument("--use_vlad", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--det_logit_scale", type=float, default=2.5)
    parser.add_argument("--anchor_mode", type=str, default="epoch3", choices=["epoch1", "epoch2", "epoch3", "step0"])
    parser.add_argument("--anchor_lambda", type=float, default=0.002)
    parser.add_argument("--anchor_lora_a", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--anchor_text_and_qk", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--anchor_keep_lora_b_zero", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--anchor_calib", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda_text_anchor", type=float, default=0.25)
    parser.add_argument("--max_family_radius", type=float, default=None)
    parser.add_argument("--use_pos_only_dice", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_squared_dice", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hybrid_squared_fg_dice", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lambda_bal_bce", type=float, default=0.25)
    parser.add_argument("--bal_bce_fg_weight", type=float, default=0.5)
    parser.add_argument("--bal_bce_any_fg", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda_stage_seg", type=float, default=0.25)
    parser.add_argument("--stage_seg_clean", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda_stage_det", type=float, default=0.20)
    parser.add_argument("--lambda_det_margin_cap", type=float, default=0.0)
    parser.add_argument("--det_margin_cap", type=float, default=5.0)
    parser.add_argument("--lambda_det_patch_contrast", type=float, default=0.0)
    parser.add_argument("--use_logit_norm_cap", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--logit_norm_cap_lambda", type=float, default=0.35)
    parser.add_argument("--logit_norm_cap_norm_cap", type=float, default=-3.5)
    parser.add_argument("--logit_norm_cap_margin_cap", type=float, default=6.0)
    parser.add_argument("--logit_norm_cap_norm_weight", type=float, default=0.20)
    parser.add_argument("--logit_norm_cap_inter_margin", type=float, default=3.0)
    parser.add_argument("--logit_norm_cap_zero_offset", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--logit_norm_cap_intra_auc", type=float, default=0.15)
    parser.add_argument("--logit_norm_cap_pos_margin_cap", type=float, default=None)
    parser.add_argument("--logit_norm_cap_neg_margin_cap", type=float, default=None)
    parser.add_argument("--logit_norm_cap_bg_pos_weight", type=float, default=0.0)
    parser.add_argument("--use_hpa_dsr", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hpa_dsr_lambda", type=float, default=0.05)
    parser.add_argument("--use_inter_pmax", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--inter_pmax_lambda", type=float, default=0.25)
    parser.add_argument("--use_tta_distill", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tta_start_epoch", type=int, default=TTA_START_EPOCH_DEFAULT)
    parser.add_argument("--lambda_tta", type=float, default=0.25)
    parser.add_argument("--phys_aug_prob", type=float, default=0.25)
    parser.add_argument("--include_grayscale", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--grad_checkpointing", action="store_true")
    parser.add_argument("--b1", choices=("arch3", "arch1", "arch2"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--allow_code_drift", action="store_true", help="Allow deliberate warm-start across code SHA changes")
    parser.add_argument("--max_steps_per_epoch", type=int, default=0, help="Optional smoke-test cap (0 = full epoch)")
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    seed_everything(args.seed, NUM_THREADS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_cuda_precision(device)
    if device.type == "cuda" and args.amp_dtype == "bf16" and not native_bf16_supported(device):
        args.amp_dtype = "fp16"
    clip_model, tokenize = load_frozen_clip(img_size=IMG_SIZE, device=device)
    if args.grad_checkpointing:
        clip_model.set_grad_checkpointing(True)

    pruning_layers = _parse_pruning_layers(args.pruning_layers)
    keep_eval = _parse_keep_ratios(args.keep_ratios_eval)
    gamma_w0_inits = _parse_gamma_w0_inits(args.gamma_w0_inits)
    seg_gamma_w0_inits = _parse_gamma_w0_inits(args.seg_gamma_w0_inits) or (0.05,) * (args.n_groups - 1) + (0.50,)
    det_gamma_w0_inits = _parse_gamma_w0_inits(args.det_gamma_w0_inits) or (0.05,) * (args.n_groups - 1) + (0.35,)
    seg_gamma_w0_mins = _parse_gamma_w0_inits(args.seg_gamma_w0_mins) or (0.0,) * (args.n_groups - 1) + (0.25,)
    det_gamma_w0_mins = _parse_gamma_w0_inits(args.det_gamma_w0_mins) or (0.0,) * (args.n_groups - 1) + (0.25,)
    seg_gamma_w0_maxs = _parse_gamma_w0_inits(args.seg_gamma_w0_maxs)
    det_gamma_w0_maxs = _parse_gamma_w0_inits(args.det_gamma_w0_maxs)
    seg_calib_init_bias = _parse_scalar_or_tuple_float(args.seg_calib_init_bias)
    det_calib_init_bias = _parse_scalar_or_tuple_float(args.det_calib_init_bias)
    image_levels = _parse_int_levels(args.image_levels)
    text_levels = _parse_int_levels(args.text_levels)
    det_tri_weights_raw = _parse_gamma_w0_inits(args.det_tri_weights)
    det_tri_weights = (
        tuple(float(x) for x in det_tri_weights_raw)
        if det_tri_weights_raw is not None
        else (0.35, 0.35, 0.30)
    )
    model = SparseSubProtoCoPSACDCLIP(
        clip_model,
        tokenizer_fn=tokenize,
        n_groups=args.n_groups,
        use_vv_seg=bool(args.use_vv_seg),
        vv_mode=str(args.vv_mode),
        image_levels=image_levels,
        text_levels=text_levels,
        dw_lora_rank=args.dw_lora_rank,
        dw_lora_alpha=float(args.dw_lora_alpha),
        dw_trust_mu=float(args.dw_trust_mu),
        dw_max_w=float(args.dw_max_w),
        smooth_dw_gate=bool(args.smooth_dw_gate),
        dw_use_silu=bool(args.dw_use_silu),
        dw_use_bias=bool(args.dw_use_bias),
        dw_use_id=bool(args.dw_use_id),
        det_nl_rank=int(args.det_nl_rank),
        det_nl_alpha=float(args.det_nl_alpha),
        head_nl_rank=args.head_nl_rank,
        head_nl_alpha=args.head_nl_alpha,
        head_nl_negative_slope=float(args.head_nl_negative_slope),
        seg_nl_act=str(args.seg_nl_act),
        det_nl_act=str(args.det_nl_act),
        head_nl_dropout=float(args.head_nl_dropout),
        zero_head_ln_bias=bool(args.zero_head_ln_bias),
        smooth_head_gamma_w0=bool(args.smooth_head_gamma_w0),
        stage_ln_clip_last_only=bool(args.stage_ln_clip_last_only),
        gamma_w0_inits=gamma_w0_inits,
        seg_gamma_w0_inits=seg_gamma_w0_inits,
        det_gamma_w0_inits=det_gamma_w0_inits,
        seg_gamma_w0_mins=seg_gamma_w0_mins,
        det_gamma_w0_mins=det_gamma_w0_mins,
        seg_gamma_w0_maxs=seg_gamma_w0_maxs,
        det_gamma_w0_maxs=det_gamma_w0_maxs,
        post_ln_head_mode=bool(args.post_ln_head_mode),
        seg_stage2_post_ln=bool(args.seg_stage2_post_ln),
        nl_gate_max=float(args.nl_gate_max),
        nl_gate_init=float(args.nl_gate_init),
        text_mode=args.text_mode,
        text_lora_rank=args.text_lora_rank,
        text_adapt_weight=float(args.text_adapt_weight),
        text_trust_mu=float(args.text_trust_mu),
        text_max_w=float(args.text_max_w),
        soft_prompt_ctx_len=args.soft_prompt_ctx_len,
        text_anchor_mode=str(args.text_anchor_mode),
        text_anchor_hinge_diff=bool(args.text_anchor_hinge_diff),
        text_cone_margin=float(args.text_cone_margin),
        text_gram_weight=float(args.text_gram_weight),
        text_stage_uniform=bool(args.text_stage_uniform),
        hybrid_alpha_max=float(args.hybrid_alpha_max),
        attn_dim=int(args.attn_dim),
        scan_dim=int(args.scan_dim),
        key_rank=int(args.key_rank),
        attn_tau=float(args.attn_tau),
        use_dcs=bool(args.use_dcs),
        shared_simplex=bool(args.shared_simplex),
        q_bias=bool(args.q_bias),
        use_cosine_qk=bool(args.use_cosine_qk),
        center_qk_keys=bool(args.center_qk_keys),
        norm_before_dfg_fusion=bool(args.norm_before_dfg_fusion),
        pruning_layers=pruning_layers,
        keep_ratios=keep_eval,
        decoder_mode=args.decoder_mode,
        blur_in_train=bool(args.blur_in_train),
        prob_space_smoothing=bool(args.prob_space_smoothing),
        decoder_bounded_gates=bool(args.decoder_bounded_gates),
        decoder_mid_kernel=int(args.decoder_mid_kernel),
        decoder_mid_sigma=float(args.decoder_mid_sigma),
        train_blur_fine_only=bool(args.train_blur_fine_only),
        unit_axis_seg_head=bool(args.unit_axis_seg_head),
        ortho_seg_diff=bool(args.ortho_seg_diff),
        use_seg_prior_bias=bool(args.use_seg_prior_bias),
        unit_axis_eps_delta=float(args.unit_axis_eps_delta),
        smooth_calib_bounds=bool(args.smooth_calib_bounds),
        seg_calib_init_scale=float(args.seg_calib_init_scale),
        seg_calib_init_bias=seg_calib_init_bias,
        seg_calib_min_scale=float(args.seg_calib_min_scale),
        seg_calib_max_scale=float(args.seg_calib_max_scale),
        seg_calib_min_bias=float(args.seg_calib_min_bias),
        seg_calib_max_bias=float(args.seg_calib_max_bias),
        seg_calib_threshold_centered=bool(args.seg_calib_threshold_centered),
        unit_axis_det_head=bool(args.unit_axis_det_head),
        ortho_det_diff=bool(args.ortho_det_diff),
        det_calib_init_scale=float(args.det_calib_init_scale),
        det_calib_init_bias=det_calib_init_bias,
        det_calib_min_scale=float(args.det_calib_min_scale),
        det_calib_max_scale=float(args.det_calib_max_scale),
        det_calib_min_bias=float(args.det_calib_min_bias),
        det_calib_max_bias=float(args.det_calib_max_bias),
        det_calib_threshold_centered=bool(args.det_calib_threshold_centered),
        det_gem_beta_max=float(args.det_gem_beta_max),
        det_gem_beta_shift=float(args.det_gem_beta_shift),
        det_seg_attn_tau=float(args.det_seg_attn_tau),
        det_gem_on_seg=bool(args.det_gem_on_seg),
        det_tri_evidence=bool(args.det_tri_evidence),
        det_tri_weights=det_tri_weights,
        det_seg_peak_fusion=bool(args.det_seg_peak_fusion),
        det_seg_peak_weight=float(args.det_seg_peak_weight),
        det_seg_peak_center=float(args.det_seg_peak_center),
        det_seg_peak_scale=float(args.det_seg_peak_scale),
        use_peer_centering=bool(args.use_peer_centering),
        peer_centering_weight=float(args.peer_centering_weight),
        peer_topk=int(args.peer_topk),
        peer_excl_radius=int(args.peer_excl_radius),
        peer_sim_thresh=float(args.peer_sim_thresh),
        peer_sim_temp=float(args.peer_sim_temp),
        peer_mode=str(args.peer_mode),
        propagate_merged_bg=args.propagate_merged_bg,
        n_bg_clusters=args.n_bg_clusters,
        bg_cluster_mode=args.bg_cluster_mode,
        t0_mode=args.t0_mode,
        use_protocops=args.use_protocops,
        proto_dim=args.proto_dim,
        boq_num_queries=args.boq_num_queries,
        shuffle_protocops_delta=args.shuffle_protocops_delta,
        mask_sinks_in_sparse_attn=args.mask_sinks_in_sparse_attn,
        use_vlad=bool(args.use_vlad),
        det_logit_scale=float(args.det_logit_scale),
    ).to(device)

    private_opt = private_sched = None
    if args.b1:
        from src import b1
        b1.install(model, args.b1)
        if args.b1 == "arch2":
            args.lr_gamma = .90
        else:
            private_opt = torch.optim.AdamW(model.private.parameters(), lr=1e-3, weight_decay=args.weight_decay)
            private_sched = StepLR(private_opt, 1, gamma=.90)
            model.private_optimizer = private_opt

    # Internal training recomputes adapted prototypes per batch and caches frozen ones on demand.
    if model.text_mode != "internal_lora_softprompt":
        model.precache_dataset_prototypes(args.dataset, device)

    anchor = ZeroOriginFamilySafeAnchor(model, rho=0.10)
    optimizer = build_optimizer(
        model,
        lr=args.lr,
        text_lr=args.text_lr,
        soft_prompt_lr=args.soft_prompt_lr,
        protocops_lr=args.protocops_lr,
        text_align_lr=args.text_align_lr,
        calib_lr=args.calib_lr,
        weight_decay=float(args.weight_decay),
    )
    scheduler = StepLR(optimizer, step_size=1, gamma=float(args.lr_gamma))
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    use_scaler = bool(args.amp and device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    dl_gen = torch.Generator()
    dl_gen.manual_seed(int(args.seed))
    train_ds = ZSADSourceTrainDataset(
        args.dataset,
        img_size=IMG_SIZE,
        phys_aug_prob=float(args.phys_aug_prob),
        include_grayscale=bool(args.include_grayscale),
    )
    det_ce_weight = compute_det_class_balance_weights(train_ds.meta) if args.det_class_balance else None
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(int(args.num_workers) > 0),
        worker_init_fn=_seed_dataloader_worker,
        generator=dl_gen,
    )

    worker_states = {}
    track_workers = args.b1 and args.num_workers > 0 and not args.max_steps_per_epoch
    if track_workers:
        loader.collate_fn = _b1_collate
    manifest_sha = _sha256_file(resolve_manifest_path(args.dataset))
    code_sha = _src_code_sha256()
    arch_cfg_cur = model.get_architecture_config()
    arch_cfg_cur["keep_ratios_eval"] = list(keep_eval)

    snapshot_epoch = {"epoch1": 1, "epoch2": 2, "epoch3": 3}.get(args.anchor_mode, 0)
    start_epoch = 1
    history = []
    if args.resume is not None:
        resume_payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        if args.b1:
            b1.restore(model, resume_payload)
            if private_opt:
                private_opt.load_state_dict(resume_payload["private_optimizer"])
                private_sched.load_state_dict(resume_payload["private_scheduler"])
        elif "b1" in resume_payload:
            raise ValueError("B-1 resume requires --b1")
        validate_resume_contract(
            resume_payload,
            dataset=args.dataset,
            seed=args.seed,
            arm_name=args.arm_name,
            code_sha=code_sha,
            manifest_sha=manifest_sha,
            arch_cfg=arch_cfg_cur,
            keep_schedule=args.keep_schedule,
            use_amp=bool(args.amp),
            amp_dtype=args.amp_dtype,
            use_tta_distill=bool(args.use_tta_distill),
            tta_start_epoch=int(args.tta_start_epoch),
            use_hpa_dsr=bool(args.use_hpa_dsr),
            use_inter_pmax=bool(args.use_inter_pmax),
            inter_pmax_lambda=float(args.inter_pmax_lambda),
            lambda_text_anchor=float(args.lambda_text_anchor),
            anchor_mode=str(args.anchor_mode),
            anchor_keep_lora_b_zero=bool(args.anchor_keep_lora_b_zero),
            anchor_calib=bool(args.anchor_calib),
            det_class_balance=bool(args.det_class_balance),
            allow_code_drift=bool(args.allow_code_drift),
        )
        model.load_adapter_state_dict(resume_payload["state_dict"], strict=True)
        if "anchor_origins" in resume_payload:
            anchor.load_state_dict(resume_payload["anchor_origins"])
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
        if "scaler_state_dict" in resume_payload:
            scaler.load_state_dict(resume_payload["scaler_state_dict"])
        restore_rng_state(resume_payload.get("rng_state", {}), dl_gen)
        start_epoch = int(resume_payload["epoch"]) + 1
        resume_ep = int(resume_payload["epoch"])
        if args.anchor_lambda > 0.0 and snapshot_epoch > 0 and start_epoch > snapshot_epoch and anchor.origin_epoch < snapshot_epoch:
            raise ValueError(
                f"Resume checkpoint at epoch {resume_ep} has origin_epoch={anchor.origin_epoch} < snapshot_epoch={snapshot_epoch} for anchor_mode={args.anchor_mode!r}"
            )
        hist_path = args.save_path / "train_history.json"
        if hist_path.exists():
            loaded_hist = json.loads(hist_path.read_text(encoding="utf-8"))
            history = [r for r in loaded_hist if int(r.get("epoch", 0)) <= resume_ep]

        if args.b1:
            if track_workers:
                from functools import partial
                worker_states = resume_payload["worker_rng"]
                if set(worker_states) != set(range(args.num_workers)):
                    raise ValueError("Worker count changed on B-1 resume")
                loader.worker_init_fn = partial(_b1_worker_init, states=worker_states)
                # Fresh workers consume a base seed; keep this draw off the restored sampler.
                loader.generator = torch.Generator().set_state(dl_gen.get_state())
            history = resume_payload["history"]
            if len(history) != resume_ep:
                raise ValueError("Invalid resume history")

    args.save_path.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, args.epochs + 1):
        if args.b1:
            model.b1_phase = b1.phase(args.b1, epoch)
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        r1, r2 = resolve_epoch_keep_ratios(
            epoch,
            keep_schedule=args.keep_schedule,
            keep_ratios_eval=keep_eval,
        )
        model.set_keep_ratios(r1, r2)
        p1_layer, p2_layer = model.pruning_layers
        k1 = model.num_patches if float(r1) >= 1.0 else max(1, int(round(float(r1) * model.num_patches)))
        k2 = k1 if float(r2) >= 1.0 else max(1, min(k1, int(round(float(r2) * model.num_patches))))
        tokens_per_tier = {
            f"blocks_1_{p1_layer}": model.num_patches,
            f"blocks_{p1_layer + 1}_{p2_layer}": k1,
            f"blocks_{p2_layer + 1}_24": k2,
        }
        alpha_cur = get_protocops_alpha_for_epoch(epoch) if (args.use_protocops and model.lite_protocops is not None) else 0.0
        beta_cur = get_dfg_beta_for_epoch(epoch) if model.attn_gateway.use_dcs else 0.0
        model.attn_gateway.set_dfg_beta(beta_cur)
        if model.lite_protocops is not None:
            model.lite_protocops.set_alpha(alpha_cur)
            set_protocops_trainable(model, optimizer, trainable=(args.use_protocops and alpha_cur > 0.0))
        alpha_sp = (
            get_hybrid_alpha_for_epoch(epoch, alpha_max=float(args.hybrid_alpha_max))
            if model.internal_text is not None
            else 0.0
        )
        if model.internal_text is not None:
            model.internal_text.set_hybrid_alpha(alpha_sp)
            set_soft_prompt_trainable(model, optimizer, trainable=(alpha_sp > 0.0))

        use_anchor_now = bool(
            args.anchor_lambda > 0.0
            and (
                args.anchor_mode == "step0"
                or (snapshot_epoch > 0 and epoch > snapshot_epoch and anchor.origin_epoch >= snapshot_epoch)
            )
        )
        tta_active = bool(args.use_tta_distill and epoch >= int(args.tta_start_epoch))
        t0 = time.perf_counter()

        step_stats = []
        budget_reports = []
        non_finite_skips = 0
        total_steps = int(args.max_steps_per_epoch) if int(args.max_steps_per_epoch) > 0 else len(loader)
        pbar = (
            tqdm(
                loader,
                total=total_steps,
                desc=f"[E{epoch:02d}/{args.epochs:02d}]",
                mininterval=5.0,
                dynamic_ncols=True,
                file=sys.stdout,
            )
            if tqdm is not None
            else None
        )
        batch_iter = pbar if pbar is not None else loader
        try:
            for step_idx, batch in enumerate(batch_iter, start=1):
                if track_workers:
                    snapshot = batch.pop("_worker_rng")
                    worker_states[snapshot.worker] = snapshot.state
                stats = train_one_step(
                    model,
                    batch,
                    args.dataset,
                    optimizer,
                    anchor=(anchor if use_anchor_now else None),
                    anchor_lambda=args.anchor_lambda,
                    lambda_text_anchor=args.lambda_text_anchor,
                    use_tta_distill=tta_active,
                    lambda_tta=args.lambda_tta,
                    scaler=scaler,
                    use_amp=args.amp,
                    amp_dtype=amp_dtype,
                    use_hpa_dsr=args.use_hpa_dsr,
                    hpa_dsr_lambda=args.hpa_dsr_lambda,
                    use_inter_pmax=bool(args.use_inter_pmax),
                    inter_pmax_lambda=float(args.inter_pmax_lambda),
                    use_pos_only_dice=bool(args.use_pos_only_dice),
                    use_squared_dice=bool(args.use_squared_dice),
                    hybrid_squared_fg_dice=bool(args.hybrid_squared_fg_dice),
                    lambda_bal_bce=float(args.lambda_bal_bce),
                    lambda_stage_seg=float(args.lambda_stage_seg),
                    stage_seg_clean=bool(args.stage_seg_clean),
                    lambda_stage_det=float(args.lambda_stage_det),
                    use_logit_norm_cap=bool(args.use_logit_norm_cap),
                    logit_norm_cap_lambda=float(args.logit_norm_cap_lambda),
                    logit_norm_cap_norm_cap=float(args.logit_norm_cap_norm_cap),
                    logit_norm_cap_margin_cap=float(args.logit_norm_cap_margin_cap),
                    logit_norm_cap_norm_weight=float(args.logit_norm_cap_norm_weight),
                    logit_norm_cap_inter_margin=float(args.logit_norm_cap_inter_margin),
                    logit_norm_cap_zero_offset=bool(args.logit_norm_cap_zero_offset),
                    logit_norm_cap_intra_auc=float(args.logit_norm_cap_intra_auc),
                    logit_norm_cap_pos_margin_cap=args.logit_norm_cap_pos_margin_cap,
                    logit_norm_cap_neg_margin_cap=args.logit_norm_cap_neg_margin_cap,
                    logit_norm_cap_bg_pos_weight=float(args.logit_norm_cap_bg_pos_weight),
                    bal_bce_fg_weight=float(args.bal_bce_fg_weight),
                    bal_bce_any_fg=bool(args.bal_bce_any_fg),
                    lambda_det_margin_cap=float(args.lambda_det_margin_cap),
                    det_margin_cap=float(args.det_margin_cap),
                    lambda_det_patch_contrast=float(args.lambda_det_patch_contrast),
                    det_label_smoothing=float(args.det_label_smoothing),
                    det_ce_weight=det_ce_weight,
                    max_family_radii=args.max_family_radius,
                )
                if stats.get("skipped_nonfinite"):
                    non_finite_skips += 1
                    if non_finite_skips > 20:
                        raise RuntimeError(
                            f"Aborting epoch {epoch}: excessive non_finite_skips={non_finite_skips} > 20."
                        )
                else:
                    step_stats.append({k: v for k, v in stats.items() if k != "budget_report"})
                    if pbar is not None:
                        pbar.set_postfix(
                            loss=f"{stats['task_loss']:.3f}",
                            seg=f"{stats['loss_seg']:.3f}",
                            det=f"{stats['loss_det']:.3f}",
                            refresh=False,
                        )
                    fams = stats.get("budget_report", {}).get("families")
                    if fams:
                        budget_reports.append(fams)
                if args.max_steps_per_epoch > 0 and step_idx >= args.max_steps_per_epoch:
                    break
        finally:
            if pbar is not None:
                pbar.close()

        if len(step_stats) == 0:
            raise RuntimeError(
                f"Epoch {epoch} completed with 0 valid optimization steps (non_finite_skips={non_finite_skips})."
            )

        if snapshot_epoch > 0 and epoch == snapshot_epoch:
            anchor.snapshot_current_as_origin(
                model,
                anchor_all_visual=True,
                epoch=snapshot_epoch,
                anchor_lora_a=bool(args.anchor_lora_a),
                anchor_text_and_qk=bool(args.anchor_text_and_qk),
                keep_lora_b_zero_origin=bool(args.anchor_keep_lora_b_zero),
                anchor_calib=bool(args.anchor_calib),
            )

        scheduler.step()
        if private_sched and model.b1_phase == "private":
            private_sched.step()
        # Synchronize optimizer LR base after StepLR: delay soft_prompt decay until E4 unfreezing
        for group in optimizer.param_groups:
            gname = group.get("name", "")
            if gname.startswith("protocops_") and (args.use_protocops and alpha_cur > 0.0):
                group["base_lr"] = float(group["lr"])
            elif gname.startswith("protocops_") and not (args.use_protocops and alpha_cur > 0.0):
                group["base_lr"] = float(group.get("base_lr", args.protocops_lr))
            elif gname == "soft_prompt":
                target_decayed_lr = float(args.soft_prompt_lr) * (float(args.lr_gamma) ** max(0, int(epoch) - 3))
                group["base_lr"] = target_decayed_lr
                group["lr"] = target_decayed_lr if (alpha_sp > 0.0) else 0.0

        fam_eff_ratios: dict[str, float] = {}
        if budget_reports:
            for fam_name in budget_reports[0]:
                vals = [float(r[fam_name]["effective_ratio"]) for r in budget_reports if fam_name in r]
                if vals:
                    fam_eff_ratios[fam_name] = sum(vals) / len(vals)

        elapsed = time.perf_counter() - t0
        row = {
            "epoch": epoch,
            "keep_schedule": args.keep_schedule,
            "keep_ratios": [r1, r2],
            "tokens_per_tier": tokens_per_tier,
            "alpha_current": float(alpha_cur),
            "hybrid_alpha_current": float(alpha_sp),
            "dfg_beta_current": float(beta_cur),
            "anchor_active": bool(use_anchor_now),
            "anchor_origin_epoch": int(anchor.origin_epoch),
            "anchor_family_effective_ratios": fam_eff_ratios,
            "calibration": {
                name: {
                    "scale_bias_by_stage": [
                        [float(v.detach()) for v in calib.scale_and_bias(i)] for i in range(model.n_groups)
                    ],
                    "mean_grad_norm": {
                        key: float(torch.stack([step["calibration_grad_norms"][key] for step in step_stats]).mean())
                        for key in step_stats[0]["calibration_grad_norms"] if key.startswith(name + ".")
                    },
                    "anchor_ratio": fam_eff_ratios.get(name, 0.0),
                }
                for name in ("seg_logit_calib", "det_logit_calib")
                if (calib := getattr(model, name)) is not None
            },
            "tta_active": tta_active,
            "non_finite_skips": non_finite_skips,
            "elapsed_sec": elapsed,
            "steps": len(step_stats),
            "mean_task_loss": sum(s["task_loss"] for s in step_stats) / len(step_stats),
            "mean_loss_seg": sum(s["loss_seg"] for s in step_stats) / len(step_stats),
            "mean_loss_det": sum(s["loss_det"] for s in step_stats) / len(step_stats),
            "mean_loss_text_anchor": sum(s["loss_text_anchor"] for s in step_stats) / len(step_stats),
            "mean_loss_inter_pmax": sum(s.get("loss_inter_pmax", 0.0) for s in step_stats) / len(step_stats),
            "mean_loss_bal_bce": sum(s.get("loss_bal_bce", 0.0) for s in step_stats) / len(step_stats),
            "mean_loss_stage_seg": sum(s.get("loss_stage_seg", 0.0) for s in step_stats) / len(step_stats),
            "mean_loss_stage_det": sum(s.get("loss_stage_det", 0.0) for s in step_stats) / len(step_stats),
        }
        if device.type == "cuda":
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        if args.b1:
            row.update(b1_phase=model.b1_phase, private_epochs=0 if not private_opt else
                       private_sched.last_epoch)
        history.append(row)

        arch_cfg = model.get_architecture_config()
        arch_cfg["keep_ratios_eval"] = list(keep_eval)
        ckpt_file = args.save_path / f"adapter_e{epoch:02d}.pth"
        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "source_dataset": args.dataset,
            "dataset": args.dataset,
            "epoch": epoch,
            "epochs_total": int(args.epochs),
            "seed": int(args.seed),
            "arm_name": str(args.arm_name),
            "keep_schedule": str(args.keep_schedule),
            "use_tta_distill": bool(args.use_tta_distill),
            "tta_start_epoch": int(args.tta_start_epoch),
            "use_hpa_dsr": bool(args.use_hpa_dsr),
            "use_inter_pmax": bool(args.use_inter_pmax),
            "inter_pmax_lambda": float(args.inter_pmax_lambda),
            "lambda_text_anchor": float(args.lambda_text_anchor),
            "anchor_mode": str(args.anchor_mode),
            "anchor_keep_lora_b_zero": bool(args.anchor_keep_lora_b_zero),
            "anchor_calib": bool(args.anchor_calib),
            "stage_seg_clean": bool(args.stage_seg_clean),
            "det_class_balance": bool(args.det_class_balance),
            "amp": bool(args.amp),
            "amp_dtype": str(args.amp_dtype),
            "resumed_with_code_drift": bool(args.allow_code_drift and args.resume is not None),
            **arch_cfg,
            "score_rule_default": "cls_only",
            "backbone_sha256": CLIP_SHA256,
            "code_sha256": code_sha,
            "manifest_sha256": manifest_sha,
            "state_dict": model.adapter_state_dict(),
        }
        if args.b1:
            payload["b1"] = b1.spec(args.b1, epoch)
            if private_opt:
                payload["private_state"] = model.private.state_dict()
        if not args.b1 or epoch in (12, 20):
            _atomic_torch_save(payload, ckpt_file)
        resume_payload_out = {
            **payload,
            "anchor_origins": anchor.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": capture_rng_state(dl_gen),
        }
        if args.b1:
            resume_payload_out["history"] = history
            resume_payload_out["worker_rng"] = worker_states
            if private_opt:
                resume_payload_out.update(private_optimizer=private_opt.state_dict(),
                                          private_scheduler=private_sched.state_dict())
        _atomic_torch_save(resume_payload_out, args.save_path / "resume_latest.pth")
        _atomic_write_text(json.dumps(history, indent=2), args.save_path / "train_history.json")
        print(json.dumps(row))

    _atomic_write_text(json.dumps(history, indent=2), args.save_path / "train_history.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
