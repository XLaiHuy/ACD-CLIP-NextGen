"""Phase 2 CPU Prototype Validation: Parameter Count, FlopCounterMode GFLOPs, Batched FPS, RAM & Prop 2 Curve."""

from __future__ import annotations

import csv
import json
import math
import sys
import time
import tracemalloc
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))

from src.clip_backbone import load_frozen_clip
from src.config import CLIP_CKPT_PATH, DEFAULT_KEEP_RATIOS, IMG_SIZE, NUM_THREADS, PRIMARY_SEED, REFERENCE_REPO_ROOT, seed_everything
from src.data import get_stratified_minibatch
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules.sink_safe_pruning import build_proportional_attn_mask


def _build_a15_baseline():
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
        soft_prompt_ctx_len=4,
    ).eval()
    ckpt = REFERENCE_REPO_ROOT / "checkpoints" / "primary" / "family_safe_A15.pth"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    for p in model.clipmodel.parameters():
        p.requires_grad_(False)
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
    model.image_adapter.load_state_dict(payload["image_adapter"], strict=True)
    model.text_adapter.load_state_dict(payload["text_adapter"], strict=True)
    model.set_dfg_beta(float(payload.get("dfg_beta_current", 0.1)))
    return model, get_multiple_adapted_text_embedding


def count_trainable_a15(model) -> int:
    return (
        sum(p.numel() for p in model.image_adapter.parameters())
        + sum(p.numel() for p in model.text_adapter.parameters())
        + sum(p.numel() for p in model.soft_prompt.parameters())
    )


def measure_flops(fn) -> float:
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            fn()
    return float(fc.get_total_flops()) / 1e9  # GFLOPs


def measure_latency_and_ram(fn, *, batch_size: int, warmup: int = 1, iters: int = 3) -> dict:
    with torch.no_grad():
        for _ in range(warmup):
            fn()
    tracemalloc.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            fn()
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total_imgs = iters * batch_size
    sec_per_img = elapsed / total_imgs
    return {
        "batch_size": batch_size,
        "iters": iters,
        "total_sec": float(elapsed),
        "ms_per_img": float(sec_per_img * 1000.0),
        "fps": float(total_imgs / elapsed),
        "peak_py_alloc_mb": float(peak_bytes / (1024.0 * 1024.0)),
    }


def run_proposition2_curve(clip_model) -> list[dict]:
    block = clip_model.visual.transformer.resblocks[8].eval()
    rows = []
    n_keep = 480
    for n_merged in (479, 890):
        for eps_bg in (0.0, 0.01, 0.05, 0.10, 0.20, 0.50):
            kept = torch.randn(n_keep, 1, 1024)
            bg_center = torch.randn(1, 1, 1024)
            noise = torch.randn(n_merged, 1, 1024)
            noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            if eps_bg > 0.0:
                # Uniformly bounded ball ||k_j - bg_center||_2 <= eps_bg
                radii = torch.rand(n_merged, 1, 1) * eps_bg
                bg_tokens = bg_center + radii * noise
            else:
                bg_tokens = bg_center.expand(n_merged, 1, 1024)
            bg_mean = bg_tokens.mean(dim=0, keepdim=True)

            x_dense = torch.cat([kept, bg_tokens], dim=0)
            x_sparse = torch.cat([kept, bg_mean], dim=0)
            mask = build_proportional_attn_mask(x_sparse.shape[0], n_merged, device=x_sparse.device, dtype=x_sparse.dtype)

            with torch.no_grad():
                y_dense, attn_dense = block(x_dense, attn_mask=None)
                y_prop, attn_prop = block(x_sparse, attn_mask=mask)
                y_naive, attn_naive = block(x_sparse, attn_mask=None)

            dense_bg_mass = attn_dense[:, :n_keep, n_keep:].sum(dim=-1, keepdim=True)
            dense_eff = torch.cat([attn_dense[:, :n_keep, :n_keep], dense_bg_mass], dim=-1)

            prop_l1 = float((dense_eff - attn_prop[:, :n_keep, :]).abs().sum(dim=-1).mean().item())
            naive_l1 = float((dense_eff - attn_naive[:, :n_keep, :]).abs().sum(dim=-1).mean().item())
            prop_out = float((y_dense[:n_keep] - y_prop[:n_keep]).abs().mean().item())
            naive_out = float((y_dense[:n_keep] - y_naive[:n_keep]).abs().mean().item())

            rows.append({
                "n_merged": n_merged,
                "eps_bg": eps_bg,
                "prop_attn_l1_mean": prop_l1,
                "naive_attn_l1_mean": naive_l1,
                "prop_output_mae": prop_out,
                "naive_output_mae": naive_out,
            })

    csv_path = NEXTGEN_ROOT / "outputs" / "results" / "prop2_perturbation_curve.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> int:
    seed_everything(PRIMARY_SEED, NUM_THREADS)
    sys.path.insert(0, str(NEXTGEN_ROOT / "skills" / "zsad-benchmark" / "scripts"))
    from run_benchmark import append_run_record

    # 1. Build ACD-CLIP++ (A15) baseline
    a15_model, get_text_fn = _build_a15_baseline()
    a15_params = count_trainable_a15(a15_model)

    # 2. Build SparseSub-ProtoCoPS-ACD-CLIP
    clip_model, tokenize = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    nextgen_model = SparseSubProtoCoPSACDCLIP(clip_model, tokenizer_fn=tokenize).eval()
    nextgen_model.set_keep_ratios(*DEFAULT_KEEP_RATIOS)
    nextgen_breakdown = nextgen_model.parameter_breakdown()
    nextgen_params = nextgen_breakdown["total_trainable"]

    visa_ds = get_stratified_minibatch("VisA", n_normal=2, n_abnormal=2, seed=PRIMARY_SEED, img_size=IMG_SIZE)
    visa_batch = next(iter(DataLoader(visa_ds, batch_size=4, shuffle=False)))
    visa_classes = list(visa_batch["class_name"])
    nextgen_model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=sorted(set(visa_classes)))
    with torch.no_grad():
        a15_text_map = get_text_fn(a15_model, "VisA", torch.device("cpu"))

    x4 = visa_batch["image"]
    x1 = x4[:1]
    c1 = visa_classes[:1]

    def _run_a15_single(x, cls_list):
        seg_t, det_t = a15_model(x)
        sf = torch.stack(seg_t, dim=0)
        df = torch.stack(det_t, dim=0)
        t_rep = torch.stack([a15_text_map[c] for c in cls_list], dim=1)  # [G, B, 768, 2]
        _ = torch.stack([torch.matmul(df[g].unsqueeze(1), t_rep[g]).squeeze(1) for g in range(3)], dim=0).mean(dim=0)
        _ = a15_model.vision_text_fusion_gate_seg(sf, t_rep, test_mode=True, domain="Industrial")

    def _run_nextgen(x, cls_list):
        nextgen_model.forward_predict(
            x,
            dataset_name="VisA",
            class_names=cls_list,
            test_mode=True,
        )

    # Exact FLOPs at batch=1 & batch=4 on real VisA images
    gflops_a15_b1 = measure_flops(lambda: _run_a15_single(x1, c1))
    gflops_nextgen_b1 = measure_flops(lambda: _run_nextgen(x1, c1))
    gflops_a15_b4 = measure_flops(lambda: _run_a15_single(x4, visa_classes))
    gflops_nextgen_b4 = measure_flops(lambda: _run_nextgen(x4, visa_classes))

    # Latency & FPS at batch=4 on real VisA images
    lat_a15_b4 = measure_latency_and_ram(lambda: _run_a15_single(x4, visa_classes), batch_size=4, warmup=1, iters=2)
    lat_nextgen_b4 = measure_latency_and_ram(lambda: _run_nextgen(x4, visa_classes), batch_size=4, warmup=1, iters=2)

    # Proposition 2 curve
    prop2_rows = run_proposition2_curve(clip_model)

    speedup_vs_single = lat_a15_b4["ms_per_img"] / max(lat_nextgen_b4["ms_per_img"], 1e-9)
    speedup_vs_tta = (4.0 * lat_a15_b4["ms_per_img"]) / max(lat_nextgen_b4["ms_per_img"], 1e-9)
    gflops_ratio = gflops_a15_b1 / max(gflops_nextgen_b1, 1e-9)
    param_ratio = a15_params / max(nextgen_params, 1)

    summary = {
        "trainable_params": {
            "acd_clip_plus_a15": a15_params,
            "sparse_sub_protocops": nextgen_breakdown,
            "reduction_factor": float(param_ratio),
        },
        "gflops": {
            "a15_single_b1": gflops_a15_b1,
            "a15_4view_tta_b1": 4.0 * gflops_a15_b1,
            "nextgen_folded_b1": gflops_nextgen_b1,
            "a15_single_b4": gflops_a15_b4,
            "nextgen_folded_b4": gflops_nextgen_b4,
            "gflops_speedup_vs_single": float(gflops_ratio),
            "gflops_speedup_vs_4tta": float(4.0 * gflops_ratio),
        },
        "cpu_throughput_b4": {
            "a15_single": lat_a15_b4,
            "nextgen_folded": lat_nextgen_b4,
            "wall_speedup_vs_single": float(speedup_vs_single),
            "wall_speedup_vs_4tta": float(speedup_vs_tta),
        },
        "prop2_curve_sample": prop2_rows,
    }

    append_run_record(
        run_id="p2_a15_single_cpu_profile_b4",
        scope="CPU_PROTOTYPE_BENCHMARK",
        model_name="ACD-CLIP++ (A15)",
        source_dataset="VisA",
        target_dataset="VisA_real_4img_batch",
        seed=PRIMARY_SEED,
        num_threads=NUM_THREADS,
        epoch=15,
        cli="python scripts/run_phase2_cpu_validation.py",
        metrics={
            "trainable_params": a15_params,
            "gflops_b1": gflops_a15_b1,
            "gflops_b4": gflops_a15_b4,
            **lat_a15_b4,
        },
        notes="CPU FlopCounterMode and warmed-up batch=4 throughput baseline on real VisA images.",
    )
    append_run_record(
        run_id="p2_sparsesub_protocops_cpu_profile_b4",
        scope="CPU_PROTOTYPE_BENCHMARK",
        model_name="SparseSub-ProtoCoPS-ACD-CLIP",
        source_dataset="VisA",
        target_dataset="VisA_real_4img_batch",
        seed=PRIMARY_SEED,
        num_threads=NUM_THREADS,
        epoch="init_folded",
        cli="python scripts/run_phase2_cpu_validation.py",
        metrics={
            "trainable_params": nextgen_params,
            "gflops_b1": gflops_nextgen_b1,
            "gflops_b4": gflops_nextgen_b4,
            "param_reduction_x": float(param_ratio),
            "gflops_speedup_vs_a15": float(gflops_ratio),
            "wall_speedup_vs_a15_single": float(speedup_vs_single),
            "wall_speedup_vs_a15_4tta": float(speedup_vs_tta),
            **lat_nextgen_b4,
        },
        notes="Folded eval() 100->65->35% CPU FlopCounterMode & batch=4 throughput profile.",
    )

    out_path = NEXTGEN_ROOT / "outputs" / "audit" / "phase2_cpu_validation.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "params_a15": a15_params,
        "params_nextgen": nextgen_params,
        "param_reduction_x": round(param_ratio, 2),
        "gflops_a15_b1": round(gflops_a15_b1, 2),
        "gflops_nextgen_b1": round(gflops_nextgen_b1, 2),
        "gflops_speedup": round(gflops_ratio, 3),
        "ms_a15_b4": round(lat_a15_b4["ms_per_img"], 1),
        "ms_nextgen_b4": round(lat_nextgen_b4["ms_per_img"], 1),
        "wall_speedup_vs_single": round(speedup_vs_single, 3),
        "wall_speedup_vs_4tta": round(speedup_vs_tta, 3),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
