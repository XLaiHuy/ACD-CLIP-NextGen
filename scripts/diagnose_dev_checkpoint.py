"""Causal MVTec Dev diagnostic over saved v8-DenseCalib / v7 checkpoints (ZERO Medical-6 access)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))

from src.config import DEFAULT_KEEP_RATIOS, IMG_SIZE, NUM_THREADS, PRIMARY_SEED, seed_everything
from src.data import CLASS_NAMES, iter_test_datasets_by_class
from src.evaluate import load_model_from_checkpoint
from src.metrics import ExactBinaryAccumulator, compute_ece, compute_exact_auroc_ap
from src.modules import compute_centered_gem_beta


def _compute_text_geometry(model, target_dataset: str, device: torch.device) -> dict:
    classes = CLASS_NAMES[target_dataset]
    with torch.no_grad():
        t_all = torch.stack([model.build_class_t0(target_dataset, c, device) for c in classes], dim=0).float()
        t0_raw = torch.stack(
            [model._get_or_compute_raw_t0(target_dataset, c, device) for c in classes], dim=0
        ).float()
        cos_na = F.cosine_similarity(t_all[..., 0], t_all[..., 1], dim=-1)
        cos_n_t0 = F.cosine_similarity(t_all[..., 0], t0_raw[..., 0], dim=-1)
        cos_a_t0 = F.cosine_similarity(t_all[..., 1], t0_raw[..., 1], dim=-1)
        t_bar = F.normalize(t_all[..., 0] + t_all[..., 1], dim=-1, eps=1e-6)
        t0_bar = F.normalize(t0_raw[..., 0] + t0_raw[..., 1], dim=-1, eps=1e-6)
        dt = t_all[..., 1] - t_all[..., 0]
        dt0 = t0_raw[..., 1] - t0_raw[..., 0]
        dt_u = dt / dt.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        dt0_u = dt0 / dt0.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        cos_carrier = (t_bar * t0_bar).sum(dim=-1)
        cos_diff = (dt_u * dt0_u).sum(dim=-1)
        t_n, t_a = t_all[..., 0], t_all[..., 1]
        inter_n, inter_a = [], []
        for g_idx in range(model.n_groups):
            gn = t_n[:, g_idx] @ t_n[:, g_idx].T
            ga = t_a[:, g_idx] @ t_a[:, g_idx].T
            off_diag = ~torch.eye(len(classes), dtype=torch.bool, device=gn.device)
            inter_n.append(round(float(gn[off_diag].mean().item()), 4))
            inter_a.append(round(float(ga[off_diag].mean().item()), 4))
        return {
            "inter_class_cos_N": inter_n,
            "inter_class_cos_A": inter_a,
            "cos_N_A_mean": [round(float(v), 4) for v in cos_na.mean(dim=0).tolist()],
            "cos_N_vs_T0_mean": [round(float(v), 4) for v in cos_n_t0.mean(dim=0).tolist()],
            "cos_A_vs_T0_mean": [round(float(v), 4) for v in cos_a_t0.mean(dim=0).tolist()],
            "cos_carrier_vs_T0_mean": [round(float(v), 4) for v in cos_carrier.mean(dim=0).tolist()],
            "cos_diff_vs_T0_mean": [round(float(v), 4) for v in cos_diff.mean(dim=0).tolist()],
            "cos_d_vs_t0_bar_max": [
                round(float(v), 4) for v in F.cosine_similarity(dt_u, t0_bar, dim=-1).abs().max(dim=0).values.tolist()
            ],
            "cos_N_A_by_class": {
                c: [round(float(v), 4) for v in cos_na[i].tolist()] for i, c in enumerate(classes)
            },
        }


def _collect_telemetry(model, target_dataset: str, device: torch.device) -> dict:
    """Inspect trained weights, text-space geometry, dead-param count, & cable forward telemetry."""
    allow = set(model.adapter_parameter_names())
    dead_params = [
        name
        for name, param in sorted(model.named_parameters(), key=lambda x: x[0])
        if name in allow and float(param.detach().float().norm().item()) == 0.0
    ]

    arch_cfg_d = model.get_architecture_config()
    weight_stats: dict = {
        "arch_version": str(arch_cfg_d.get("arch_version", "unknown")),
        "det_seg_peak_fusion": bool(arch_cfg_d.get("det_seg_peak_fusion", False)),
        "use_vv_seg": bool(arch_cfg_d.get("use_vv_seg", False)),
        "vv_mode": str(arch_cfg_d.get("vv_mode", "none")),
        "image_levels": arch_cfg_d.get("image_levels"),
        "text_levels": arch_cfg_d.get("text_levels"),
        "text_mode": str(model.text_mode),
        "dw_trust_mu": float(getattr(model, "dw_trust_mu", 1.0)),
        "total_trainable": int(model.parameter_breakdown()["total_trainable"]),
        "dead_param_count": len(dead_params),
        "dead_param_names": dead_params[:20],
        "alpha_current": float(model.lite_protocops.alpha_current) if model.lite_protocops is not None else None,
        "hybrid_alpha_current": float(model.internal_text.hybrid_alpha_current) if model.internal_text is not None else None,
        "protocops_out_proj_norm": (
            float(model.lite_protocops.out_proj.weight.detach().float().norm().item())
            if model.lite_protocops is not None
            else None
        ),
        "decoder_mode": str(model.decoder.decoder_mode),
        "prob_space_smoothing": bool(getattr(model.decoder, "prob_space_smoothing", False)),
        "decoder_gate_raw_scale": float(model.decoder.gate_raw_scale.detach().float().item()),
        "decoder_gate_bias": float(model.decoder.gate_bias.detach().float().item()),
        "decoder_conf_raw_scale": float(model.decoder.conf_raw_scale.detach().float().item()),
        "decoder_conf_bias": float(model.decoder.conf_bias.detach().float().item()),
        "seg_calib_threshold_centered": bool(
            getattr(getattr(model, "seg_logit_calib", None), "threshold_centered", False)
        ),
        "seg_logit_scales": (
            [round(float(model.seg_logit_calib.scale_and_bias(g)[0].item()), 4) for g in range(model.n_groups)]
            if getattr(model, "seg_logit_calib", None) is not None
            else None
        ),
        "seg_logit_biases": (
            [round(float(model.seg_logit_calib.scale_and_bias(g)[1].item()), 4) for g in range(model.n_groups)]
            if getattr(model, "seg_logit_calib", None) is not None
            else None
        ),
        "det_logit_scales": (
            [round(float(model.det_logit_calib.scale_and_bias(g)[0].item()), 4) for g in range(model.n_groups)]
            if getattr(model, "det_logit_calib", None) is not None
            else None
        ),
        "det_logit_biases": (
            [round(float(model.det_logit_calib.scale_and_bias(g)[1].item()), 4) for g in range(model.n_groups)]
            if getattr(model, "det_logit_calib", None) is not None
            else None
        ),
        "det_tri_cls_scale": (
            round(float(model.det_tri_cls_calib.scale_and_bias(0)[0].item()), 4)
            if getattr(model, "det_tri_cls_calib", None) is not None
            else None
        ),
        "det_tri_cls_bias": (
            round(float(model.det_tri_cls_calib.scale_and_bias(0)[1].item()), 4)
            if getattr(model, "det_tri_cls_calib", None) is not None
            else None
        ),
        "seg_prior_bias": (
            round(float(2.0 * torch.sigmoid(model.seg_prior_bias.detach().float()).item()), 4)
            if getattr(model, "seg_prior_bias", None) is not None
            else None
        ),
        "vlad_raw_gamma": (
            [float(x) for x in model.vpr_gates.vlad_raw_gamma.detach().float().tolist()]
            if model.vpr_gates.vlad_raw_gamma is not None
            else None
        ),
        "gem_raw_p": [float(x) for x in model.vpr_gates.gem_raw_p.detach().float().tolist()],
        "gem_raw_beta": [float(x) for x in model.vpr_gates.gem_raw_beta.detach().float().tolist()],
        "gem_beta_eff": [
            float(
                compute_centered_gem_beta(
                    x,
                    beta_max=float(getattr(model, "det_gem_beta_max", 0.12)),
                    beta_shift=float(getattr(model, "det_gem_beta_shift", 1.0)),
                ).item()
            )
            for x in model.vpr_gates.gem_raw_beta.detach().float()
        ],
        "dcs_raw_gamma": (
            [float(x) for x in model.attn_gateway.dcs_raw_gamma.detach().float().tolist()]
            if model.attn_gateway.dcs_raw_gamma is not None
            else None
        ),
        "direction_logits_norms": (
            [float(b.scan.direction_logits.detach().float().norm().item()) for b in model.attn_gateway.dcs_branches]
            if model.attn_gateway.dcs_branches is not None
            else None
        ),
        "stages": [],
    }
    for s_idx in range(model.n_groups):
        iw = model.m_i_w[s_idx].i_w.detach().float()
        dw = model.dw_adapters[s_idx]
        text_norm = (
            float(model.internal_text.lora_adapters[s_idx].lora_B.detach().float().norm().item())
            if model.internal_text is not None
            else float(model.text_aligner.lora_Bs[s_idx].detach().float().norm().item())
        )
        weight_stats["stages"].append({
            "stage": s_idx,
            "m_i_w_mean": float(iw.mean().item()),
            "lora_A_norm": float(dw.lora_A.detach().float().norm().item()),
            "lora_B_norm": float(dw.lora_B.detach().float().norm().item()),
            "seg_gamma_w0": float(model.task_heads.seg_proj[s_idx].effective_gamma_w0().detach().float().item()),
            "det_gamma_w0": float(model.task_heads.det_proj[s_idx].effective_gamma_w0().detach().float().item()),
            "seg_nl_eta": (
                model.task_heads.seg_proj[s_idx].effective_nl_eta()
                if hasattr(model.task_heads.seg_proj[s_idx], "effective_nl_eta")
                else None
            ),
            "det_nl_eta": (
                model.task_heads.det_proj[s_idx].effective_nl_eta()
                if hasattr(model.task_heads.det_proj[s_idx], "effective_nl_eta")
                else None
            ),
            "seg_lora_B_lin_norm": float(model.task_heads.seg_proj[s_idx].lora_B_lin.detach().float().norm().item()),
            "det_lora_B_lin_norm": float(model.task_heads.det_proj[s_idx].lora_B_lin.detach().float().norm().item()),
            "seg_lora_B_nl_norm": float(model.task_heads.seg_proj[s_idx].lora_B_nl.detach().float().norm().item()),
            "det_lora_B_nl_norm": float(model.task_heads.det_proj[s_idx].lora_B_nl.detach().float().norm().item()),
            "text_lora_B_norm": text_norm,
        })

    # Inspect unseen MVTec text geometry (cos(N, A) & inter-class consistency)
    text_geometry = _compute_text_geometry(model, target_dataset, device)

    sample_batch = None
    for cls_name, ds in iter_test_datasets_by_class(target_dataset, img_size=model.img_size):
        if cls_name == "cable":
            sample_batch = next(iter(DataLoader(ds, batch_size=8, shuffle=False)))
            break
    if sample_batch is None:
        _, ds0 = next(iter(iter_test_datasets_by_class(target_dataset, img_size=model.img_size)))
        sample_batch = next(iter(DataLoader(ds0, batch_size=8, shuffle=False)))

    stage_act: dict[int, dict[str, float]] = {}
    orig_apply = model._apply_dw_stage

    def _wrapped_apply(stage_idx: int, patch_grid: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), torch.autocast(device_type=patch_grid.device.type, enabled=False):
            t_fp32 = patch_grid.float()
            t_norm = t_fp32.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            u = model.dw_adapters[stage_idx](t_fp32 / t_norm)
            mu = max(float(getattr(model, "dw_trust_mu", 1.0)), 1e-6)
            u_scaled = u / mu
            u_sq = u_scaled.square().sum(dim=-1, keepdim=True)
            i_raw = model.m_i_w[stage_idx].i_w.float().to(device=t_fp32.device)
            if getattr(model, "smooth_dw_gate", False):
                w_max = float(getattr(model, "dw_max_w", 0.25))
                i_pos = F.softplus(i_raw, beta=10.0)
                w = w_max * (i_pos / torch.sqrt(i_pos.square() + w_max * w_max))
            else:
                w = i_raw.clamp(0.0, float(getattr(model, "dw_max_w", 1.0)))
            eff_decay = w * (u_sq / (1.0 + u_sq))
            scaled_adapt = t_norm * (u_scaled / torch.sqrt(1.0 + u_sq))
            out_t = (1.0 - eff_decay) * t_fp32 + w * scaled_adapt
            res_delta = out_t - t_fp32
            stage_act[stage_idx] = {
                "t_norm_mean": float(t_norm.mean().item()),
                "u_unit_norm_mean": float(u.norm(dim=-1).mean().item()),
                "u_scaled_norm_mean": float(u_scaled.norm(dim=-1).mean().item()),
                "scaled_adapt_norm_mean": float(scaled_adapt.norm(dim=-1).mean().item()),
                "effective_ratio": float((res_delta.norm(dim=-1) / t_norm.squeeze(-1).clamp_min(1e-6)).mean().item()),
            }
        return orig_apply(stage_idx, patch_grid)

    model._apply_dw_stage = _wrapped_apply
    try:
        imgs = sample_batch["image"].to(device)
        c_names = list(sample_batch["class_name"])
        with torch.no_grad():
            t0_batch = torch.stack([model.build_class_t0(target_dataset, c, device) for c in c_names], dim=0)
            vis = model.forward_visual_and_prototypes(imgs, t0_batch, force_dense=False)
            out = model.forward_predict(
                imgs,
                dataset_name=target_dataset,
                class_names=c_names,
                test_mode=False,
                force_dense=False,
                return_aux=True,
            )
            seg_map = out["seg_out"][:, 1].float().cpu()
            det_logits = out["det_logits"].float().cpu()
            s1 = vis["stage1_stats"]
            if model.use_protocops and model.lite_protocops is not None and s1 is not None:
                main_text, _ = model.lite_protocops(
                    t0_batch,
                    s1["normal_proto"],
                    s1["abnormal_proto"],
                    s1["anom_confidence"],
                    contrast_gap=s1["contrast_gap"],
                    patch_tokens=vis["proto_patch_tokens"],
                    sink_mask=vis["proto_sink_mask"],
                )
                group_text = main_text.permute(1, 0, 2, 3)
            else:
                group_text = t0_batch
            st_logits = []
            w_dust = vis.get("w_dust")
            spatial_pool_w = (1.0 - w_dust.float()) if w_dust is not None else None
            bsz = imgs.shape[0]
            dfg_routing = []
            t0_frozen_b = None
            if getattr(model, "ortho_seg_diff", False) or getattr(model, "ortho_det_diff", False):
                t0_frozen_b = torch.stack(
                    [model._get_or_compute_raw_t0(target_dataset, c, device) for c in c_names],
                    dim=0,
                ).float()
            stage_margin_stats = []
            for s_idx in range(model.n_groups):
                seg_tok = vis["seg_tokens"][s_idx]
                stage_sink = vis["stage_sink_masks"][s_idx]
                fused_text, dfg_stats = model.attn_gateway.forward_stage(
                    s_idx,
                    seg_tok,
                    group_text,
                    non_sink_mask=~stage_sink,
                    spatial_weights=spatial_pool_w,
                )
                row_dfg = {
                    "stage": s_idx,
                    "w_stage_mean": [round(float(v), 4) for v in dfg_stats["w_stage"].float().mean(dim=0).tolist()],
                    "w_normal_mean": [round(float(v), 4) for v in dfg_stats["w_normal"].float().mean(dim=0).tolist()],
                    "w_abnormal_mean": [round(float(v), 4) for v in dfg_stats["w_abnormal"].float().mean(dim=0).tolist()],
                }
                if "w_normal_raw" in dfg_stats:
                    row_dfg["w_normal_raw_mean"] = [
                        round(float(v), 4) for v in dfg_stats["w_normal_raw"].float().mean(dim=0).tolist()
                    ]
                if "w_abnormal_raw" in dfg_stats:
                    row_dfg["w_abnormal_raw_mean"] = [
                        round(float(v), 4) for v in dfg_stats["w_abnormal_raw"].float().mean(dim=0).tolist()
                    ]
                dfg_routing.append(row_dfg)
                t0_bar_s = None
                if getattr(model, "ortho_seg_diff", False) and t0_frozen_b is not None:
                    t0_bar_s = F.normalize(
                        torch.einsum("bg,bgd->bd", dfg_stats["w_stage"].float(), t0_frozen_b[..., 0] + t0_frozen_b[..., 1]),
                        dim=-1,
                        eps=1e-6,
                    )
                seg_flat = model.compute_stage_seg_logits(
                    s_idx,
                    seg_tok,
                    fused_text,
                    t0_bar=t0_bar_s,
                    group_text=(group_text if getattr(model, "norm_before_dfg_fusion", False) else None),
                    w_stage=(dfg_stats["w_stage"] if getattr(model, "norm_before_dfg_fusion", False) else None),
                    t0_frozen_b=(t0_frozen_b if getattr(model, "norm_before_dfg_fusion", False) else None),
                )
                sm_g = (seg_flat[..., 1] - seg_flat[..., 0]).float()
                stage_margin_stats.append({
                    "stage": s_idx,
                    "min": round(float(sm_g.min().item()), 4),
                    "mean": round(float(sm_g.mean().item()), 4),
                    "max": round(float(sm_g.max().item()), 4),
                })
                st_logits.append(seg_flat.permute(0, 2, 1).view(bsz, 2, model.grid_side, model.grid_side))
            w_fine = model.decoder.compute_w_fine(torch.stack(st_logits, dim=0).mean(dim=0)).float().cpu()
    finally:
        model._apply_dw_stage = orig_apply

    q_vals = torch.quantile(seg_map.flatten(), torch.tensor([0.0, 0.5, 0.95, 0.99, 1.0])).tolist()
    return {
        "weights": weight_stats,
        "text_geometry": text_geometry,
        "batch_class": str(sample_batch["class_name"][0]),
        "dw_stage_activations": [stage_act[i] for i in sorted(stage_act)],
        "dfg_routing": dfg_routing,
        "stage_seg_margin_stats": stage_margin_stats,
        "w_fine_mean": float(w_fine.mean().item()),
        "det_logits_absmax": float(det_logits.abs().max().item()),
        "det_logits_diff_std": float((det_logits[:, 1] - det_logits[:, 0]).std().item()),
        "seg_map_quantiles_0_50_95_99_100": [round(float(v), 6) for v in q_vals],
    }


@torch.no_grad()
def _run_fast_mvtec_probe(
    model,
    *,
    name: str,
    target_dataset: str,
    keep_ratios: tuple[float, float],
    force_dense: bool,
    decoder_mode: str,
    use_protocops: bool,
    alpha: float,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> dict:
    """Run exact fast MVTec evaluation across cls_only / hybrid / industrial rules."""
    orig_dec_mode = model.decoder.decoder_mode
    orig_use_proto = model.use_protocops
    orig_alpha = model.lite_protocops.alpha_current if model.lite_protocops is not None else 0.0
    orig_keep = model.keep_ratios

    model.eval()
    model.set_keep_ratios(keep_ratios[0], keep_ratios[1])
    model.decoder.decoder_mode = str(decoder_mode)
    model.use_protocops = bool(use_protocops and model.lite_protocops is not None)
    if model.lite_protocops is not None:
        model.lite_protocops.set_alpha(float(alpha))

    per_class: dict[str, dict] = {}
    t0 = time.perf_counter()
    try:
        for cls_name, ds in iter_test_datasets_by_class(target_dataset, img_size=model.img_size):
            cls_spool = Path(tempfile.mkdtemp(prefix=f"diag_{name}_{cls_name}_"))
            cls_bin = ExactBinaryAccumulator(cls_spool)
            cls_labels: list[int] = []
            cls_det: list[float] = []
            cls_pmax: list[float] = []
            cls_pm_neg: list[float] = []
            try:
                loader = DataLoader(
                    ds,
                    batch_size=int(batch_size),
                    shuffle=False,
                    num_workers=int(num_workers),
                    pin_memory=(device.type == "cuda"),
                )
                for batch in loader:
                    imgs = batch["image"].to(device)
                    seg_map, det_prob = model.forward_predict(
                        imgs,
                        dataset_name=target_dataset,
                        class_names=list(batch["class_name"]),
                        test_mode=True,
                        force_dense=bool(force_dense),
                        return_aux=False,
                    )
                    seg_np = seg_map.detach().float().cpu().numpy().astype(np.float32)
                    pmax_np = seg_np.reshape(seg_np.shape[0], -1).max(axis=1).astype(np.float64)
                    det_np = det_prob.detach().float().cpu().numpy().astype(np.float64)
                    mask_np = (batch["mask"][:, 0].numpy() > 0).astype(np.uint8)
                    lbl_np = batch["label"].numpy().astype(np.uint8)

                    cls_bin.update(seg_np, mask_np)
                    cls_labels.extend(lbl_np.tolist())
                    cls_det.extend(det_np.tolist())
                    cls_pmax.extend(pmax_np.tolist())
                    for yi, pmi in zip(lbl_np.tolist(), pmax_np.tolist()):
                        if yi == 0:
                            cls_pm_neg.append(float(pmi))

                px_auc, px_ap = cls_bin.compute()
                y = np.asarray(cls_labels, dtype=np.uint8)
                s_det = np.asarray(cls_det, dtype=np.float64)
                s_pm = np.asarray(cls_pmax, dtype=np.float64)
                rules = {
                    "cls_only": s_det,
                    "hybrid": 0.5 * s_det + 0.5 * s_pm,
                    "industrial": 0.9 * s_det + 0.1 * s_pm,
                }
                img_stats = {}
                for rname, rscores in rules.items():
                    ia, ip = compute_exact_auroc_ap(rscores, y)
                    ie = compute_ece(rscores, y)
                    img_stats[rname] = (float(ia * 100.0), float(ip * 100.0), float(ie))
                per_class[cls_name] = {
                    "pixel_auroc": float(px_auc * 100.0),
                    "pixel_ap": float(px_ap * 100.0),
                    "pmax_norm_med": float(np.median(cls_pm_neg)) if cls_pm_neg else 0.0,
                    "img": img_stats,
                }
            finally:
                cls_bin.cleanup()
                shutil.rmtree(cls_spool, ignore_errors=True)
    finally:
        model.decoder.decoder_mode = orig_dec_mode
        model.use_protocops = orig_use_proto
        if model.lite_protocops is not None:
            model.lite_protocops.set_alpha(orig_alpha)
        model.set_keep_ratios(orig_keep[0], orig_keep[1])

    elapsed = time.perf_counter() - t0
    cls_vals = list(per_class.values())
    rule_macro = {}
    for rname in ("cls_only", "hybrid", "industrial"):
        rule_macro[rname] = {
            "image_auroc": round(float(np.mean([v["img"][rname][0] for v in cls_vals])), 2),
            "image_ap": round(float(np.mean([v["img"][rname][1] for v in cls_vals])), 2),
            "image_ece": round(float(np.mean([v["img"][rname][2] for v in cls_vals])), 4),
        }

    return {
        "probe": name,
        "elapsed_sec": round(elapsed, 2),
        "pixel_auroc": round(float(np.mean([v["pixel_auroc"] for v in cls_vals])), 2),
        "pixel_ap": round(float(np.mean([v["pixel_ap"] for v in cls_vals])), 2),
        "pmax_norm_med_mean": round(float(np.mean([v["pmax_norm_med"] for v in cls_vals])), 5),
        "hazelnut_px_ap": round(per_class["hazelnut"]["pixel_ap"], 2),
        "metal_nut_px_ap": round(per_class["metal_nut"]["pixel_ap"], 2),
        "cable_px_ap": round(per_class["cable"]["pixel_ap"], 2),
        "transistor_px_ap": round(per_class["transistor"]["pixel_ap"], 2),
        "image_rules": rule_macro,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast causal Dev diagnostic on MVTec only.")
    parser.add_argument("--ckpt_dir", type=Path, required=True)
    parser.add_argument("--target", type=str, default="MVTec")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs_probe", type=str, default="5,10")
    parser.add_argument("--only_epoch_curve", action="store_true")
    args = parser.parse_args()

    if args.target != "MVTec":
        raise ValueError(f"diagnose_dev_checkpoint.py only permits target='MVTec', got {args.target!r}")

    seed_everything(PRIMARY_SEED, NUM_THREADS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    avail_ckpts = sorted(args.ckpt_dir.glob("adapter_e*.pth"))
    if not avail_ckpts:
        raise FileNotFoundError(f"No adapter_e*.pth found under {args.ckpt_dir}")
    final_path = avail_ckpts[-1]
    final_ep = final_path.stem.replace("adapter_", "").upper()
    model, payload_final = load_model_from_checkpoint(final_path, target_dataset="MVTec", device=device)
    model.eval()
    model.precache_dataset_prototypes("MVTec", device, CLASS_NAMES["MVTec"])

    if not args.only_epoch_curve:
        telemetry = _collect_telemetry(model, "MVTec", device)
        print(f"\n=== WEIGHT & ACTIVATION TELEMETRY ({final_ep}, cable batch) ===")
        print(json.dumps(telemetry, indent=2))

    probes = []
    keep_eval = tuple(payload_final.get("keep_ratios_eval", DEFAULT_KEEP_RATIOS))
    def_dec = str(payload_final.get("decoder_mode", "stationary_multiscale"))
    def_proto = bool(payload_final.get("use_protocops", False))
    def_alpha = float(payload_final.get("alpha_current", 0.20))

    if not args.only_epoch_curve:
        e_final_specs = [
            (f"{final_ep}_{def_dec}", (float(keep_eval[0]), float(keep_eval[1])), True, def_dec, def_proto, def_alpha),
            (f"{final_ep}_fixed_7x7", (1.0, 1.0), True, "fixed_7x7", def_proto, def_alpha),
            (f"{final_ep}_no_blur", (1.0, 1.0), True, "no_blur", def_proto, def_alpha),
        ]
        if def_proto:
            e_final_specs.append((f"{final_ep}_no_protocops", (1.0, 1.0), True, def_dec, False, 0.0))

        for p_name, kr, fd, dm, up, al in e_final_specs:
            res = _run_fast_mvtec_probe(
                model,
                name=p_name,
                target_dataset="MVTec",
                keep_ratios=kr,
                force_dense=fd,
                decoder_mode=dm,
                use_protocops=up,
                alpha=al,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=device,
            )
            probes.append(res)
            print(f"[PROBE] {json.dumps(res)}")

    probe_epochs = [int(x.strip()) for x in args.epochs_probe.split(",") if x.strip()]
    for ep_num in probe_epochs:
        ep_tag = f"E{ep_num:02d}_{def_dec}"
        fname = f"adapter_e{ep_num:02d}.pth"
        ck_p = args.ckpt_dir / fname
        if not ck_p.exists():
            continue
        pl = torch.load(ck_p, map_location="cpu", weights_only=False)
        model.load_adapter_state_dict(pl["state_dict"], strict=True)
        if model.internal_text is not None and "hybrid_alpha_current" in pl:
            model.internal_text.set_hybrid_alpha(float(pl["hybrid_alpha_current"]))
        if model.lite_protocops is not None and "alpha_current" in pl:
            model.lite_protocops.set_alpha(float(pl["alpha_current"]))
        if "dfg_beta_current" in pl:
            model.attn_gateway.set_dfg_beta(float(pl["dfg_beta_current"]))
        model.eval()
        model.precache_dataset_prototypes("MVTec", device, CLASS_NAMES["MVTec"])
        t_geom = _compute_text_geometry(model, "MVTec", device)
        pl_keep = tuple(pl.get("keep_ratios_eval", keep_eval))
        res = _run_fast_mvtec_probe(
            model,
            name=ep_tag,
            target_dataset="MVTec",
            keep_ratios=(float(pl_keep[0]), float(pl_keep[1])),
            force_dense=True,
            decoder_mode=str(pl.get("decoder_mode", def_dec)),
            use_protocops=bool(pl.get("use_protocops", def_proto)),
            alpha=float(pl.get("alpha_current", def_alpha)),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
        res["text_cos_s2"] = {
            "inter_N": t_geom["inter_class_cos_N"][-1],
            "inter_A": t_geom["inter_class_cos_A"][-1],
            "cos_NA": t_geom["cos_N_A_mean"][-1],
            "cos_N_vs_T0": t_geom["cos_N_vs_T0_mean"],
            "cos_A_vs_T0": t_geom["cos_A_vs_T0_mean"],
            "cos_carrier_vs_T0": t_geom["cos_carrier_vs_T0_mean"],
            "cos_diff_vs_T0": t_geom["cos_diff_vs_T0_mean"],
        }
        probes.append(res)
        print(f"[PROBE] {json.dumps(res)}")

    print("\n=== SUMMARY TABLE (MVTec N=1725) ===")
    header = (
        "| Probe | Px_AUROC | Px_AP | pmN_med | haz_AP | nut_AP | cab_AP | trn_AP | "
        "Img(cls) | Img(hyb) | Img(ind) | Time(s) |"
    )
    sep = "|" + "|".join(["---"] * 12) + "|"
    print(header)
    print(sep)
    for r in probes:
        ir = r["image_rules"]
        row = (
            f"| {r['probe']} | {r['pixel_auroc']:.2f} | {r['pixel_ap']:.2f} | {r['pmax_norm_med_mean']:.4f} | "
            f"{r['hazelnut_px_ap']:.2f} | {r['metal_nut_px_ap']:.2f} | {r['cable_px_ap']:.2f} | {r['transistor_px_ap']:.2f} | "
            f"{ir['cls_only']['image_auroc']:.2f}/{ir['cls_only']['image_ap']:.2f} | "
            f"{ir['hybrid']['image_auroc']:.2f}/{ir['hybrid']['image_ap']:.2f} | "
            f"{ir['industrial']['image_auroc']:.2f}/{ir['industrial']['image_ap']:.2f} | "
            f"{r['elapsed_sec']:.1f} |"
        )
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
