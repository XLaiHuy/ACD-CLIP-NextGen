"""Phase 1A CPU Forensic Controls: Source Domain, Oracle vs Universal, Blur 9x9 Erasure & thresholds=1000."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchmetrics.functional import average_precision as tm_ap
from torchmetrics.functional import auroc as tm_auroc

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = NEXTGEN_ROOT.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))

from src.clip_backbone import load_frozen_clip
from src.config import CLIP_CKPT_PATH, IMG_SIZE, NUM_THREADS, PRIMARY_SEED, REFERENCE_REPO_ROOT, seed_everything
from src.data import DOMAINS, get_stratified_minibatch
from src.metrics import compute_exact_auroc_ap
from src.modules.sink_safe_pruning import gaussian_blur2d


def _build_ref_acdclip(ckpt_path: Path, *, mode: str):
    if str(REFERENCE_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REFERENCE_REPO_ROOT))
    import dataset.info  # noqa: F401
    import model.clip as ref_clip
    from model.adapter import ACDCLIP
    from utils import get_multiple_adapted_text_embedding

    ref_clip._MODEL_CKPT_PATHS["ViT-L-14-336"] = CLIP_CKPT_PATH
    clip_model = ref_clip.create_model(
        model_name="ViT-L-14-336",
        img_size=IMG_SIZE,
        pretrained="openai",
        precision="fp32",
        device="cpu",
        require_pretrained=True,
    )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if mode == "baseline":
        model = ACDCLIP(clip_model=clip_model, n_groups=3, dfg_mode="mlp").eval()
        model.image_adapter.load_state_dict(payload["image_adapter"], strict=True)
        model.text_adapter.load_state_dict(payload["text_adapter"], strict=True)
    else:
        model = ACDCLIP(
            clip_model=clip_model,
            n_groups=3,
            lora_rank=16,
            lora_alpha=2.0,
            conv_lora_rank=8,
            conv_lora_alpha=2.0,
            conv_kernel_size_list=[3, 5],
            dfg_mode="attn",
            dfg_attn_dim=256,
            dfg_attn_tau=8.0,
            use_ss2d_dfg=True,
            dfg_gamma_max=0.2,
            dfg_ss2d_fusion="weight_residual",
            dfg_beta=0.10,
            dfg_beta_schedule="warmup010",
            dfg_beta_target=0.10,
            dfg_beta_current=0.10,
            soft_prompt_ctx_len=4,
        ).eval()
        for p in model.clipmodel.parameters():
            p.requires_grad_(False)
        model.image_adapter.load_state_dict(payload["image_adapter"], strict=True)
        model.text_adapter.load_state_dict(payload["text_adapter"], strict=True)
        if payload.get("use_hybrid_soft_prompt") or payload.get("prompt_mode") == "hybrid":
            model.prompt_mode = "hybrid"
            model.use_hybrid_soft_prompt = True
            model.use_soft_prompt = False
            if "soft_prompt" in payload:
                model.soft_prompt.load_state_dict(payload["soft_prompt"], strict=True)
            model.hybrid_alpha_current = float(payload.get("hybrid_alpha_current", 0.2))
        else:
            model.use_hybrid_soft_prompt = False
        model.dfg_weight_residual_fp32 = bool(payload.get("dfg_weight_residual_fp32", True))
        model.set_dfg_beta(float(payload.get("dfg_beta_current", payload.get("dfg_beta", 0.1))))
    return model, get_multiple_adapted_text_embedding, payload


@torch.no_grad()
def extract_stage_logits(model, text_emb: torch.Tensor, images: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Run forward once and return raw [B, 2, 37, 37] stage logits + image cls logits."""
    seg_tokens, det_tokens = model(images)
    seg_features = torch.stack(seg_tokens, dim=0)
    det_features = torch.stack(det_tokens, dim=0)
    bsz = seg_features.shape[1]
    t_rep = text_emb.unsqueeze(1).repeat(1, bsz, 1, 1)  # [G, B, 768, 2]
    cls_logits = torch.stack([
        torch.matmul(det_features[g].unsqueeze(1), t_rep[g]).squeeze(1)
        for g in range(det_features.shape[0])
    ], dim=0).mean(dim=0)

    group_seg_logits = []
    t_perm = t_rep.permute(1, 0, 2, 3)  # [B, G, 768, 2]
    for g in range(model.n_groups):
        img_feat = 10.0 * seg_features[g]
        if model.dfg_mode == "mlp":
            gw = model.image_adapter["vision_text_gate"][g](seg_features[g].mean(dim=1, keepdim=True)).squeeze(1)
            gw = F.softmax(gw.view(bsz, model.n_groups, 2), dim=1)
            fused_t = (t_perm * gw.unsqueeze(2)).sum(dim=1)
        else:
            fused_t = model._vision_text_attention_fusion(seg_features[g], t_perm, g)
        fused = torch.matmul(img_feat, fused_t)  # [B, 1369, 2]
        group_seg_logits.append(fused.permute(0, 2, 1).view(bsz, 2, 37, 37))
    return group_seg_logits, cls_logits


def decode_from_stage_logits(group_logits: list[torch.Tensor], policy: str) -> torch.Tensor:
    if policy == "blur_9x9_s15":
        blurred = [gaussian_blur2d(g, (9, 9), (1.5, 1.5)) for g in group_logits]
    elif policy == "blur_7x7_s10":
        blurred = [gaussian_blur2d(g, (7, 7), (1.0, 1.0)) for g in group_logits]
    elif policy == "blur_3x3_s06":
        blurred = [gaussian_blur2d(g, (3, 3), (0.6, 0.6)) for g in group_logits]
    elif policy == "dual_3x3_7x7":
        blurred = [
            0.5 * gaussian_blur2d(g, (3, 3), (0.6, 0.6)) + 0.5 * gaussian_blur2d(g, (7, 7), (1.2, 1.2))
            for g in group_logits
        ]
    elif policy == "no_blur":
        blurred = group_logits
    else:
        raise ValueError(policy)

    up = torch.stack([
        F.interpolate(b, size=IMG_SIZE, mode="bilinear", align_corners=True)
        for b in blurred
    ], dim=0).mean(dim=0)
    return F.softmax(up, dim=1)[:, 1]


def analytical_blur_peak_retention() -> dict:
    """Measure exact peak signal attenuation of a 1.04%-area lesion (~14 patches) on 37x37 grid."""
    grid = torch.zeros((1, 1, 37, 37), dtype=torch.float32)
    # 13-patch disk (13 / 1369 = 0.950%, matching Liver CT's ~0.88%-1.04% mean lesion area)
    yy, xx = torch.meshgrid(torch.arange(37), torch.arange(37), indexing="ij")
    disk = ((yy - 18).square() + (xx - 18).square()) <= 4.3
    grid[0, 0, disk] = 1.0
    area_frac = float(disk.float().mean().item())

    b9 = gaussian_blur2d(grid, (9, 9), (1.5, 1.5))
    b7 = gaussian_blur2d(grid, (7, 7), (1.2, 1.2))
    b3 = gaussian_blur2d(grid, (3, 3), (0.6, 0.6))
    dual = 0.5 * b3 + 0.5 * b7
    return {
        "synthetic_lesion_patches": int(disk.sum().item()),
        "synthetic_area_fraction": area_frac,
        "blur_9x9_sigma15_peak_retention": float(b9.max().item()),
        "blur_7x7_sigma12_peak_retention": float(b7.max().item()),
        "blur_3x3_sigma06_peak_retention": float(b3.max().item()),
        "dual_3x3_7x7_peak_retention": float(dual.max().item()),
    }


def summarize_published_registry() -> dict:
    reg_path = WORKSPACE_ROOT / "code" / "audit" / "published_reference_registry.csv"
    rows = list(csv.DictReader(reg_path.open("r", encoding="utf-8")))
    by_method_level: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for r in rows:
        by_method_level.setdefault((r["method"], r["level"]), {})[r["dataset"]] = (
            float(r["auc"]),
            float(r["ap"]),
        )
    med6 = ["CVC-ColonDB", "CVC-ClinicDB", "Colon-Kvasir", "BrainMRI", "Liver CT", "Retina OCT"]
    summary = {}
    for n_label in ("ACD-CLIP (N=2)", "ACD-CLIP (N=3)", "ACD-CLIP (N=4)", "ACD-CLIP (N=6)"):
        d = by_method_level[(n_label, "pixel")]
        summary[n_label] = {
            "med6_mean_auc": float(np.mean([d[k][0] for k in med6])),
            "med6_mean_ap": float(np.mean([d[k][1] for k in med6])),
            "retina_ap": d["Retina OCT"][1],
            "brain_ap": d["BrainMRI"][1],
            "liver_ap": d["Liver CT"][1],
        }
    return summary


def main() -> int:
    seed_everything(PRIMARY_SEED, NUM_THREADS)

    # Import run logger
    sys.path.insert(0, str(NEXTGEN_ROOT / "skills" / "zsad-benchmark" / "scripts"))
    from run_benchmark import append_run_record

    # Deterministic small balanced slices for CPU forensic comparison
    slices = {
        "Liver": get_stratified_minibatch("Liver", n_normal=6, n_abnormal=6, seed=PRIMARY_SEED, max_abnormal_area_frac=0.015),
        "Retina": get_stratified_minibatch("Retina", n_normal=6, n_abnormal=6, seed=PRIMARY_SEED),
        "Brain": get_stratified_minibatch("Brain", n_normal=6, n_abnormal=6, seed=PRIMARY_SEED),
        "Colon_colonDB": get_stratified_minibatch("Colon_colonDB", n_normal=0, n_abnormal=8, seed=PRIMARY_SEED),
    }

    checkpoints = [
        ("ACDCLIP_Local_E09_VisA", "baseline", "VisA", 9, REFERENCE_REPO_ROOT / "checkpoints" / "baseline" / "acd_clip_local_e09.pth"),
        ("ACDCLIP_Plus_A15_VisA", "plus", "VisA", 15, REFERENCE_REPO_ROOT / "checkpoints" / "primary" / "family_safe_A15.pth"),
        ("ACDCLIP_Plus_E7_VisA", "plus", "VisA", 7, REFERENCE_REPO_ROOT / "checkpoints" / "exploratory" / "visa_source_E7.pth"),
        ("ACDCLIP_Plus_E1_MVTec", "plus", "MVTec_all_supervised", 1, REFERENCE_REPO_ROOT / "checkpoints" / "exploratory" / "mvtec_source_E1.pth"),
    ]

    forensic_results: dict = {
        "blur_peak_retention_theory": analytical_blur_peak_retention(),
        "published_n_groups_registry": summarize_published_registry(),
        "checkpoint_comparisons": {},
        "blur_and_threshold_controls": {},
    }

    # Preload slice tensors once
    loaded_slices = {}
    for ds_name, ds in slices.items():
        batch = next(iter(DataLoader(ds, batch_size=len(ds), shuffle=False)))
        loaded_slices[ds_name] = batch

    for label, mode, src_ds, epoch_num, ckpt_p in checkpoints:
        model, get_text_fn, _ = _build_ref_acdclip(ckpt_p, mode=mode)
        forensic_results["checkpoint_comparisons"][label] = {}
        for ds_name, batch in loaded_slices.items():
            t0 = time.perf_counter()
            with torch.no_grad():
                text_emb = get_text_fn(model, ds_name, torch.device("cpu"))[ds_name]
                stage_logits, cls_logits = extract_stage_logits(model, text_emb, batch["image"])
                masks_np = (batch["mask"][:, 0].numpy() > 0).astype(np.uint8)
                labels_np = batch["label"].numpy().astype(np.uint8)
                cls_probs = F.softmax(cls_logits, dim=1)[:, 1].numpy()

                map_9x9 = decode_from_stage_logits(stage_logits, "blur_9x9_s15").numpy()
                px_auc, px_ap = compute_exact_auroc_ap(map_9x9, masks_np, metric_thresholds=None, pixel_stride=1)

                img_auc = img_ap = None
                if 0 < int(labels_np.sum()) < int(labels_np.size):
                    img_auc, img_ap = compute_exact_auroc_ap(cls_probs, labels_np, metric_thresholds=None, pixel_stride=1)

                entry = {
                    "n_images": int(masks_np.shape[0]),
                    "pixel_auroc": float(px_auc * 100.0),
                    "pixel_ap": float(px_ap * 100.0),
                    "image_auroc": None if img_auc is None else float(img_auc * 100.0),
                    "image_ap": None if img_ap is None else float(img_ap * 100.0),
                    "elapsed_sec": time.perf_counter() - t0,
                }
                forensic_results["checkpoint_comparisons"][label][ds_name] = entry
                append_run_record(
                    run_id=f"p1a_{label}_{ds_name}_exact9x9",
                    scope="CPU_MINIBATCH_FORENSIC_CONTROL",
                    model_name=label,
                    source_dataset=src_ds,
                    target_dataset=ds_name,
                    seed=PRIMARY_SEED,
                    num_threads=NUM_THREADS,
                    epoch=epoch_num,
                    score_rule="cls_only",
                    metric_thresholds=None,
                    pixel_stride=1,
                    cli="python scripts/run_phase1a_forensics.py",
                    metrics=entry,
                    notes="Stratified balanced CPU mini-batch control (NOT full-dataset benchmark).",
                )

                # For baseline E09 and A15, run blur kernel & thresholds=1000 diagnostic on exact same features
                if label in ("ACDCLIP_Local_E09_VisA", "ACDCLIP_Plus_A15_VisA") and ds_name in ("Liver", "Retina", "Colon_colonDB"):
                    ctrl = {}
                    for pol in ("blur_9x9_s15", "blur_3x3_s06", "dual_3x3_7x7", "no_blur"):
                        m_pol = decode_from_stage_logits(stage_logits, pol).numpy()
                        auc_p, ap_p = compute_exact_auroc_ap(m_pol, masks_np, metric_thresholds=None, pixel_stride=1)
                        ctrl[pol] = {"pixel_auroc": float(auc_p * 100.0), "pixel_ap": float(ap_p * 100.0)}
                        append_run_record(
                            run_id=f"p1a_{label}_{ds_name}_{pol}",
                            scope="CPU_MINIBATCH_FORENSIC_CONTROL",
                            model_name=label,
                            source_dataset=src_ds,
                            target_dataset=ds_name,
                            seed=PRIMARY_SEED,
                            num_threads=NUM_THREADS,
                            epoch=epoch_num,
                            metric_thresholds=None,
                            pixel_stride=1,
                            cli="python scripts/run_phase1a_forensics.py",
                            metrics=ctrl[pol],
                            notes=f"Pre-upsample blur ablation ({pol}) on identical forward features.",
                        )
                    # Demonstrate thresholds=1000 binned collapse on identical 9x9 map
                    p_t = torch.from_numpy(map_9x9).reshape(-1)
                    y_t = torch.from_numpy(masks_np).reshape(-1).long()
                    bin_auc = float(tm_auroc(p_t, y_t, task="binary", thresholds=1000).item() * 100.0)
                    bin_ap = float(tm_ap(p_t, y_t, task="binary", thresholds=1000).item() * 100.0)
                    ctrl["binned_thresholds_1000_on_9x9"] = {"pixel_auroc": bin_auc, "pixel_ap": bin_ap}
                    append_run_record(
                        run_id=f"p1a_{label}_{ds_name}_binned1000",
                        scope="CPU_MINIBATCH_FORENSIC_CONTROL",
                        model_name=label,
                        source_dataset=src_ds,
                        target_dataset=ds_name,
                        seed=PRIMARY_SEED,
                        num_threads=NUM_THREADS,
                        epoch=epoch_num,
                        metric_thresholds=1000,
                        pixel_stride=1,
                        cli="python scripts/run_phase1a_forensics.py",
                        metrics=ctrl["binned_thresholds_1000_on_9x9"],
                        notes="Deliberate reproduction of torchmetrics thresholds=1000 binning collapse.",
                    )
                    forensic_results["blur_and_threshold_controls"][f"{label}__{ds_name}"] = ctrl

    out_path = NEXTGEN_ROOT / "outputs" / "audit" / "phase1a_forensic_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(forensic_results, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(forensic_results["blur_peak_retention_theory"], indent=2))
    print(json.dumps(forensic_results["blur_and_threshold_controls"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
