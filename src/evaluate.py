"""Disk-spooled benchmark_exact (metric_thresholds=None, pixel_stride=1) evaluator."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack, closing
import gc
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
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
    configure_cuda_precision, native_bf16_supported,
    CLIP_SHA256,
    DEFAULT_BG_CLUSTER_MODE,
    DEFAULT_KEEP_RATIOS,
    DEFAULT_N_BG_CLUSTERS,
    IMG_SIZE,
    NUM_THREADS,
    PRIMARY_SEED,
    SINK_MAX_COUNT,
    SINK_NEIGHBOR_RATIO_THRESHOLD,
    SINK_RATIO_THRESHOLD,
    seed_everything,
)
from src.data import (
    CLASS_NAMES,
    assert_no_source_target_leakage,
    compute_exploratory_exclusion_sets,
    iter_test_datasets_by_class,
)
from src.metrics import (
    ExactBinaryAccumulator,
    StreamingPROAccumulator,
    compute_ece,
    compute_exact_ap,
    compute_exact_auroc_ap,
    compute_pixel_score_histograms,
    extract_cluster_id,
)
from src.model import SparseSubProtoCoPSACDCLIP
from src.train import CHECKPOINT_SCHEMA_VERSION


INDUSTRIAL_EVAL_DATASETS = frozenset({"MVTec", "VisA", "BTAD", "MPDD", "RSDD"})
AGNOSTIC = "stationary_multiscale"


def resolve_eval_decoder_mode(target_dataset: str, eval_decoder_mode: str, ckpt_decoder_mode: str) -> str:
    if eval_decoder_mode == "ckpt":
        return str(ckpt_decoder_mode)
    if eval_decoder_mode == "domain_acd":
        return "fixed_7x7" if target_dataset in INDUSTRIAL_EVAL_DATASETS else "fixed_9x9"
    return str(eval_decoder_mode)


def apply_eval_overrides(model, target_dataset, *, eval_decoder_mode="ckpt",
                         override_peer_centering=None, override_peer_mode=None) -> dict:
    if not hasattr(model, "_checkpoint_decoder_mode"):
        model._checkpoint_decoder_mode = model.decoder.decoder_mode
    mode = resolve_eval_decoder_mode(target_dataset, eval_decoder_mode, model._checkpoint_decoder_mode)
    if mode not in model.decoder.VALID_MODES or override_peer_mode not in (None, "mean", "q25_norm_gate"):
        raise ValueError("Invalid decoder or peer override")
    model.decoder_mode = model.decoder.decoder_mode = mode
    if override_peer_centering is not None:
        model.use_peer_centering = override_peer_centering
    if override_peer_mode is not None:
        model.peer_mode = override_peer_mode
    return {"decoder_mode": mode, "use_peer_centering": model.use_peer_centering, "peer_mode": model.peer_mode}


def add_eval_overrides(parser):
    parser.add_argument("--eval_decoder_mode", default="ckpt",
                        choices=["ckpt", "domain_acd", AGNOSTIC, "fixed_7x7", "fixed_9x9"])
    parser.add_argument("--also_eval_domain_agnostic", action="store_true")
    parser.add_argument("--override_peer_centering", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--override_peer_mode", choices=["mean", "q25_norm_gate"])


def brain_metric_passes(free_gib, dual, holdout=False):
    # Two exclusion cohorts each add binary and PRO spools. Reserve conservatively.
    copies = 3 if holdout else 1
    if free_gib < 17.5 * copies:
        raise OSError(f"Brain needs at least {17.5 * copies} GiB scratch, found {free_gib:.2f} GiB")
    return 2 if dual and free_gib < 36 * copies else 1


@torch.no_grad()
def evaluate_dataset(
    model: SparseSubProtoCoPSACDCLIP,
    target_dataset: str,
    *,
    source_dataset: str = "VisA",
    batch_size: int = 8,
    score_rule: str = "cls_only",
    metric_thresholds: None = None,
    pixel_stride: int = 1,
    keep_ratios: tuple[float, float] | None = None,
    save_predictions_path: Path | None = None,
    spool_root: Path | None = None,
    num_workers: int = 0,
    amp: bool = False,
    amp_dtype: str = "fp16",
    skip_holdout_cohorts: bool = False,
    eval_decoder_mode: str | None = None,
    also_eval_domain_agnostic: bool = False,
    override_peer_centering: bool | None = None,
    override_peer_mode: str | None = None,
) -> dict:
    """Evaluate frozen model in exact disk-spooled mode (metric_thresholds=None, pixel_stride=1).

    Reports BOTH Per-Class Macro (matching ACD-CLIP-Plus) AND Pooled Micro, plus Confirmatory Holdout
    (excluding Phase-1A exploratory image IDs) on Medical-6.
    """
    if metric_thresholds is not None:
        raise ValueError("benchmark_exact requires metric_thresholds=None")
    if int(pixel_stride) != 1:
        raise ValueError("benchmark_exact requires pixel_stride=1")
    if score_rule not in ("cls_only", "hybrid", "industrial"):
        raise ValueError(f"Unsupported score_rule: {score_rule!r}")

    assert_no_source_target_leakage(source_dataset, target_dataset)

    device = next(model.parameters()).device
    configure_cuda_precision(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    if eval_decoder_mode is not None or override_peer_centering is not None or override_peer_mode is not None:
        apply_eval_overrides(model, target_dataset, eval_decoder_mode=eval_decoder_mode or "ckpt",
                             override_peer_centering=override_peer_centering, override_peer_mode=override_peer_mode)
    if keep_ratios is not None:
        model.set_keep_ratios(*keep_ratios)
    scratch = Path(spool_root or tempfile.gettempdir())
    scratch.mkdir(parents=True, exist_ok=True)
    dual = also_eval_domain_agnostic
    passes = 1
    if target_dataset == "Brain":
        passes = brain_metric_passes(shutil.disk_usage(scratch).free / 2**30, dual, not skip_holdout_cohorts)
    model.precache_dataset_prototypes(target_dataset, device, CLASS_NAMES[target_dataset])
    eff_dtype = torch.bfloat16 if amp and amp_dtype == "bf16" and native_bf16_supported(device) else torch.float16
    primary = getattr(getattr(model, "decoder", None), "decoder_mode", "ckpt")
    paths = [save_predictions_path]
    if dual:
        path = save_predictions_path
        paths.append(None if path is None else path.with_name(path.stem + "_domain_agnostic.npz"))

    # With limited scratch, keep Brain's second maps and binary masks in host
    # memory (~4.65 GiB). Replay only the metric stream after freeing the first spool.
    deferred = deque()

    def run_pass(indices):
        with ExitStack() as stack:
            sinks = []
            for index in indices:
                directory = stack.enter_context(tempfile.TemporaryDirectory(dir=scratch, prefix="eval_"))
                sink = stack.enter_context(closing(_metric_stream(
                    target_dataset, source_dataset, score_rule, paths[index], Path(directory), skip_holdout_cohorts
                )))
                next(sink)
                sinks.append(sink)
            if indices == [1]:
                while deferred:
                    sinks[0].send(deferred.popleft())
                return [sinks[0].send(None)]
            deferred.clear()
            for cls_name, ds in iter_test_datasets_by_class(target_dataset, img_size=model.img_size):
                if passes == 2:
                    deferred.append(cls_name)
                for sink in sinks:
                    sink.send(cls_name)
                loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=int(num_workers),
                                    pin_memory=device.type == "cuda")
                batches = tqdm(loader, desc=f"[Eval {target_dataset}:{cls_name}]", mininterval=3.0,
                               dynamic_ncols=True, file=sys.stdout, leave=False) if tqdm else loader
                try:
                    for batch in batches:
                        images = batch["image"].to(device, non_blocking=device.type == "cuda")
                        with torch.amp.autocast(device_type=device.type, dtype=eff_dtype,
                                                enabled=amp and device.type == "cuda"):
                            names = list(batch["class_name"])
                            if dual:
                                outputs = model.forward_predict(
                                    images, dataset_name=target_dataset, class_names=names,
                                    test_mode=True, force_dense=False, extra_decoder_modes=(AGNOSTIC,),
                                )
                            else:
                                outputs = model.forward_predict(
                                    images, dataset_name=target_dataset, class_names=names,
                                    test_mode=True, force_dense=False,
                                )
                        for i, sink in enumerate(sinks):
                            sink.send((batch, outputs[0] if i == 0 else outputs[2][AGNOSTIC], outputs[1]))
                        if passes == 2:
                            metadata = {"file_name": batch["file_name"], "label": batch["label"].clone(),
                                        "mask": batch["mask"] > 0}
                            deferred.append((metadata, outputs[2][AGNOSTIC].cpu(), outputs[1].cpu()))
                        del outputs, images
                finally:
                    if tqdm:
                        batches.close()
                for sink in sinks:
                    sink.send(None)
                if passes == 2:
                    deferred.append(None)
            return [sink.send(None) for sink in sinks]

    results = []
    for indices in ([[0], [1]] if passes == 2 else [list(range(len(paths)))]):
        while True:
            try:
                completed = run_pass(indices)
                for item in completed:
                    item["eval_batch_size"] = batch_size
                results.extend(completed)
                break
            except torch.cuda.OutOfMemoryError:
                if device.type != "cuda" or batch_size <= 8 or indices == [1]:
                    raise
                batch_size = 16 if batch_size > 16 else 8
                print(f"Retrying {target_dataset} with eval batch size {batch_size}", file=sys.stderr)
            gc.collect()
            torch.cuda.empty_cache()
    for index, result in enumerate(results):
        if device.type == "cuda":
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        result.update(decoder_mode=AGNOSTIC if index else primary,
                      eval_passes=1, metric_passes=passes, use_peer_centering=getattr(model, "use_peer_centering", False),
                      peer_mode=getattr(model, "peer_mode", None))
    if dual:
        results[0]["domain_agnostic"] = results[1]
    return results[0]


def _metric_stream(target_dataset, source_dataset, score_rule, save_predictions_path, work_spool, skip_holdout_cohorts):
    """Receive class names and batches, each terminated by None. One independent spool per decoder."""
    exploratory_set, cluster_or_nd_set = compute_exploratory_exclusion_sets(target_dataset)
    has_holdout = not skip_holdout_cohorts and bool(exploratory_set)
    single_class = len(CLASS_NAMES[target_dataset]) == 1
    pooled_bin = ExactBinaryAccumulator(work_spool / "pooled_bin")
    pooled_pro = StreamingPROAccumulator(work_spool / "pooled_pro")
    img_excl_bin = ExactBinaryAccumulator(work_spool / "img_excl_bin", allow_undefined=True) if has_holdout else None
    img_excl_pro = StreamingPROAccumulator(work_spool / "img_excl_pro") if has_holdout else None
    clust_excl_bin = ExactBinaryAccumulator(work_spool / "clust_excl_bin", allow_undefined=True) if has_holdout else None
    clust_excl_pro = StreamingPROAccumulator(work_spool / "clust_excl_pro") if has_holdout else None

    all_labels: list[int] = []
    all_cls_scores: list[float] = []
    all_max_scores: list[float] = []
    all_img_ap: list[float] = []
    all_pos_hists: list[np.ndarray] = []
    all_neg_hists: list[np.ndarray] = []
    all_image_ids: list[str] = []
    all_classes: list[str] = []
    all_clusters: list[str] = []
    all_is_exploratory: list[bool] = []
    all_is_cluster_or_nd: list[bool] = []
    per_class_results: dict[str, dict] = {}

    t0 = time.perf_counter()
    try:
        while (cls_name := (yield)) is not None:
            cls_bin = pooled_bin if single_class else ExactBinaryAccumulator(work_spool / f"cls_{cls_name}_bin")
            cls_pro = pooled_pro if single_class else StreamingPROAccumulator(work_spool / f"cls_{cls_name}_pro")
            cls_labels: list[int] = []
            cls_scores: list[float] = []
            try:
                while (record := (yield)) is not None:
                    batch, seg_map, det_prob = record
                    seg_np = seg_map.detach().float().cpu().numpy().astype(np.float32)
                    mask_np = (batch["mask"][:, 0].numpy() > 0).astype(np.uint8)
                    lbl_np = batch["label"].numpy().astype(np.uint8)
                    det_np = det_prob.detach().float().cpu().numpy().astype(np.float32)
                    pmax_np = seg_np.reshape(seg_np.shape[0], -1).max(axis=1)
                    if score_rule == "hybrid":
                        img_scores_batch = 0.5 * det_np + 0.5 * pmax_np
                    elif score_rule == "industrial":
                        img_scores_batch = 0.9 * det_np + 0.1 * pmax_np
                    else:
                        img_scores_batch = det_np

                    pooled_bin.update(seg_np, mask_np)
                    pooled_pro.update(seg_np, mask_np)
                    if not single_class:
                        cls_bin.update(seg_np, mask_np)
                        cls_pro.update(seg_np, mask_np)

                    fnames = list(batch["file_name"])
                    for b_i in range(seg_np.shape[0]):
                        fn = fnames[b_i]
                        is_exp = fn in exploratory_set
                        is_cl_exp = fn in cluster_or_nd_set
                        if has_holdout:
                            if not is_exp:
                                img_excl_bin.update(seg_np[b_i:b_i + 1], mask_np[b_i:b_i + 1])
                                img_excl_pro.update(seg_np[b_i:b_i + 1], mask_np[b_i:b_i + 1])
                            if not is_cl_exp:
                                clust_excl_bin.update(seg_np[b_i:b_i + 1], mask_np[b_i:b_i + 1])
                                clust_excl_pro.update(seg_np[b_i:b_i + 1], mask_np[b_i:b_i + 1])

                        y_i = int(lbl_np[b_i])
                        sc_i = float(img_scores_batch[b_i])
                        cls_labels.append(y_i)
                        cls_scores.append(sc_i)
                        all_labels.append(y_i)
                        all_cls_scores.append(float(det_np[b_i]))
                        all_max_scores.append(float(pmax_np[b_i]))
                        all_image_ids.append(fn)
                        all_classes.append(cls_name)
                        all_clusters.append(extract_cluster_id(target_dataset, fn, cls_name))
                        all_is_exploratory.append(is_exp)
                        all_is_cluster_or_nd.append(is_cl_exp)

                        m_i = mask_np[b_i]
                        ph_i, nh_i = compute_pixel_score_histograms(seg_np[b_i], m_i)
                        all_pos_hists.append(ph_i)
                        all_neg_hists.append(nh_i)
                        pos_sum = int(m_i.sum())
                        if 0 < pos_sum < m_i.size:
                            px_ap_i = compute_exact_ap(
                                seg_np[b_i], m_i, metric_thresholds=None, pixel_stride=1
                            )
                            all_img_ap.append(float(px_ap_i * 100.0))
                        else:
                            all_img_ap.append(float("nan"))
                c_auc, c_ap = cls_bin.compute()
                c_pro = cls_pro.compute()
                cls_lbl_arr = np.asarray(cls_labels, dtype=np.uint8)
                cls_sc_arr = np.asarray(cls_scores, dtype=np.float64)
                if 0 < int(cls_lbl_arr.sum()) < int(cls_lbl_arr.size):
                    c_img_auc, c_img_ap = compute_exact_auroc_ap(cls_sc_arr, cls_lbl_arr)
                    c_ece = compute_ece(cls_sc_arr, cls_lbl_arr)
                else:
                    c_img_auc = c_img_ap = c_ece = None
                per_class_results[cls_name] = {
                    "n_images": int(cls_lbl_arr.size),
                    "pixel_auroc": float(c_auc * 100.0),
                    "pixel_ap": float(c_ap * 100.0),
                    "pro": float(c_pro * 100.0),
                    "image_auroc": None if c_img_auc is None else float(c_img_auc * 100.0),
                    "image_ap": None if c_img_ap is None else float(c_img_ap * 100.0),
                    "image_ece": c_ece,
                }
            finally:
                if not single_class:
                    cls_bin.cleanup()
                    cls_pro.cleanup()

        elapsed = time.perf_counter() - t0
        if single_class and per_class_results:
            only_cls = next(iter(per_class_results.values()))
            pooled_px_auc = only_cls["pixel_auroc"] / 100.0
            pooled_px_ap = only_cls["pixel_ap"] / 100.0
            pooled_pro_val = only_cls["pro"] / 100.0
        else:
            pooled_px_auc, pooled_px_ap = pooled_bin.compute()
            pooled_pro_val = pooled_pro.compute()

        labels_np = np.asarray(all_labels, dtype=np.uint8)
        cls_np = np.asarray(all_cls_scores, dtype=np.float64)
        pmax_np = np.asarray(all_max_scores, dtype=np.float64)
        if score_rule == "hybrid":
            pooled_img_scores = 0.5 * cls_np + 0.5 * pmax_np
        elif score_rule == "industrial":
            pooled_img_scores = 0.9 * cls_np + 0.1 * pmax_np
        else:
            pooled_img_scores = cls_np
        if 0 < int(labels_np.sum()) < int(labels_np.size):
            pooled_img_auc, pooled_img_ap = compute_exact_auroc_ap(pooled_img_scores, labels_np)
            pooled_ece = compute_ece(pooled_img_scores, labels_np)
        else:
            pooled_img_auc = pooled_img_ap = pooled_ece = None

        cls_vals = list(per_class_results.values())
        macro_px_auc = float(np.mean([v["pixel_auroc"] for v in cls_vals]))
        macro_px_ap = float(np.mean([v["pixel_ap"] for v in cls_vals]))
        macro_pro = float(np.mean([v["pro"] for v in cls_vals]))
        img_auc_vals = [v["image_auroc"] for v in cls_vals if v["image_auroc"] is not None]
        img_ap_vals = [v["image_ap"] for v in cls_vals if v["image_ap"] is not None]
        ece_vals = [v["image_ece"] for v in cls_vals if v["image_ece"] is not None]
        macro_img_auc = None if not img_auc_vals else float(np.mean(img_auc_vals))
        macro_img_ap = None if not img_ap_vals else float(np.mean(img_ap_vals))
        macro_ece = None if not ece_vals else float(np.mean(ece_vals))

        def _summarize_cohort(bin_acc, pro_acc, flags_list):
            if not has_holdout or bin_acc is None or pro_acc is None:
                return None
            keep_mask = ~np.asarray(flags_list, dtype=bool)
            if not keep_mask.any():
                return {"n_images": 0, "excluded_exploratory_count": int((~keep_mask).sum()), "pixel_auroc": None, "pixel_ap": None, "pro": None, "image_auroc": None, "image_ap": None, "image_ece": None}
            h_auc, h_ap = bin_acc.compute()
            h_pro = pro_acc.compute()
            h_lbl = labels_np[keep_mask]
            h_sc = pooled_img_scores[keep_mask]
            if 0 < int(h_lbl.sum()) < int(h_lbl.size):
                h_img_auc, h_img_ap = compute_exact_auroc_ap(h_sc, h_lbl)
                h_ece = compute_ece(h_sc, h_lbl)
            else:
                h_img_auc = h_img_ap = h_ece = None
            return {
                "n_images": int(keep_mask.sum()),
                "excluded_exploratory_count": int((~keep_mask).sum()),
                "pixel_auroc": None if h_auc is None else float(h_auc * 100.0),
                "pixel_ap": None if h_ap is None else float(h_ap * 100.0),
                "pro": float(h_pro * 100.0),
                "image_auroc": None if h_img_auc is None else float(h_img_auc * 100.0),
                "image_ap": None if h_img_ap is None else float(h_img_ap * 100.0),
                "image_ece": h_ece,
            }

        img_excl_metrics = _summarize_cohort(img_excl_bin, img_excl_pro, all_is_exploratory)
        clust_excl_metrics = _summarize_cohort(clust_excl_bin, clust_excl_pro, all_is_cluster_or_nd)

        if save_predictions_path is not None:
            save_predictions_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                save_predictions_path,
                target_dataset=np.array(target_dataset),
                source_dataset=np.array(source_dataset),
                score_rule=np.array(score_rule),
                image_ids=np.asarray(all_image_ids),
                class_names=np.asarray(all_classes),
                cluster_ids=np.asarray(all_clusters),
                labels=labels_np,
                det_scores=cls_np,
                pmax_scores=pmax_np,
                image_scores=pooled_img_scores,
                per_image_pixel_ap=np.asarray(all_img_ap, dtype=np.float64),
                pixel_pos_hist=np.stack(all_pos_hists, axis=0).astype(np.int32),
                pixel_neg_hist=np.stack(all_neg_hists, axis=0).astype(np.int32),
                is_exploratory=np.asarray(all_is_exploratory, dtype=bool),
                is_cluster_or_neardup_exploratory=np.asarray(all_is_cluster_or_nd, dtype=bool),
            )

        yield {
            "target_dataset": target_dataset,
            "source_dataset": source_dataset,
            "evaluator_mode": "benchmark_exact",
            "n_images": int(labels_np.size),
            "n_classes": len(per_class_results),
            "score_rule": score_rule,
            # Default primary endpoints match ACD-CLIP-Plus macro-over-classes convention
            "pixel_auroc": macro_px_auc,
            "pixel_ap": macro_px_ap,
            "pro": macro_pro,
            "image_auroc": macro_img_auc,
            "image_ap": macro_img_ap,
            "image_ece": macro_ece,
            "macro_pixel_auroc": macro_px_auc,
            "macro_pixel_ap": macro_px_ap,
            "macro_pro": macro_pro,
            "macro_image_auroc": macro_img_auc,
            "macro_image_ap": macro_img_ap,
            "macro_image_ece": macro_ece,
            "pooled_pixel_auroc": float(pooled_px_auc * 100.0),
            "pooled_pixel_ap": float(pooled_px_ap * 100.0),
            "pooled_pro": float(pooled_pro_val * 100.0),
            "pooled_image_auroc": None if pooled_img_auc is None else float(pooled_img_auc * 100.0),
            "pooled_image_ap": None if pooled_img_ap is None else float(pooled_img_ap * 100.0),
            "pooled_image_ece": pooled_ece,
            "image_exclusion_sensitivity": img_excl_metrics,
            "cluster_disjoint_holdout": clust_excl_metrics,
            "confirmatory_holdout": clust_excl_metrics,
            "per_class": per_class_results,
            "predictions_path": None if save_predictions_path is None else str(save_predictions_path),
            "elapsed_sec": elapsed,
            "fps": float(labels_np.size / max(elapsed, 1e-9)),
        }
    finally:
        pooled_bin.cleanup()
        pooled_pro.cleanup()
        if img_excl_bin is not None:
            img_excl_bin.cleanup()
        if img_excl_pro is not None:
            img_excl_pro.cleanup()
        if clust_excl_bin is not None:
            clust_excl_bin.cleanup()
        if clust_excl_pro is not None:
            clust_excl_pro.cleanup()



def load_model_from_checkpoint(
    ckpt_path: Path,
    *,
    target_dataset: str,
    cli_source_dataset: str | None = None,
    device: torch.device | str = "cpu",
):
    """Strictly validate checkpoint schema, source lock, CLIP SHA, and adapter state_dict."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint payload type in {ckpt_path}")

    required_fields = ("schema_version", "source_dataset", "backbone_sha256", "state_dict")
    missing = [f for f in required_fields if f not in payload]
    if missing:
        raise ValueError(f"Checkpoint {ckpt_path} missing required contract fields: {missing}")

    if int(payload["schema_version"]) != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint schema_version={payload['schema_version']} != expected {CHECKPOINT_SCHEMA_VERSION}"
        )
    if str(payload["backbone_sha256"]) != CLIP_SHA256:
        raise ValueError("Checkpoint backbone_sha256 mismatch with verified ViT-L-14-336px.pt")

    ckpt_source = str(payload["source_dataset"])
    if cli_source_dataset is not None and str(cli_source_dataset) != ckpt_source:
        raise ValueError(
            f"CLI --source_dataset={cli_source_dataset!r} contradicts checkpoint source_dataset={ckpt_source!r}"
        )

    assert_no_source_target_leakage(ckpt_source, target_dataset)

    clip_model, tokenize = load_frozen_clip(img_size=int(payload.get("img_size", IMG_SIZE)), device=device)
    p_layers = payload.get("pruning_layers")
    pruning_layers = (int(p_layers[0]), int(p_layers[1])) if p_layers is not None else None
    keep_eval = tuple(payload.get("keep_ratios_eval", DEFAULT_KEEP_RATIOS))
    gamma_w0_cfg = payload.get("gamma_w0_inits")
    gamma_w0_inits = None if gamma_w0_cfg is None else tuple(float(x) for x in gamma_w0_cfg)
    sd_ckpt = payload["state_dict"]
    img_w_cfg = payload.get("image_adapt_weights")
    image_adapt_weight_val = (
        tuple(float(x) for x in img_w_cfg)
        if img_w_cfg is not None
        else float(payload.get("image_adapt_weight", 0.20))
    )
    seg_gw0_raw = payload.get("seg_gamma_w0_inits", None)
    seg_gamma_w0_inits = tuple(float(x) for x in seg_gw0_raw) if seg_gw0_raw is not None else None
    det_gw0_raw = payload.get("det_gamma_w0_inits", None)
    det_gamma_w0_inits = tuple(float(x) for x in det_gw0_raw) if det_gw0_raw is not None else None
    seg_mins_raw = payload.get("seg_gamma_w0_mins", None)
    seg_gamma_w0_mins = tuple(float(x) for x in seg_mins_raw) if seg_mins_raw is not None else None
    det_mins_raw = payload.get("det_gamma_w0_mins", None)
    det_gamma_w0_mins = tuple(float(x) for x in det_mins_raw) if det_mins_raw is not None else None
    seg_maxs_raw = payload.get("seg_gamma_w0_maxs", None)
    seg_gamma_w0_maxs = tuple(float(x) for x in seg_maxs_raw) if seg_maxs_raw is not None else None
    det_maxs_raw = payload.get("det_gamma_w0_maxs", None)
    det_gamma_w0_maxs = tuple(float(x) for x in det_maxs_raw) if det_maxs_raw is not None else None
    seg_ib_raw = payload.get("seg_calib_init_bias", 1.0)
    seg_calib_init_bias = tuple(float(x) for x in seg_ib_raw) if isinstance(seg_ib_raw, (list, tuple)) else float(seg_ib_raw)
    det_ib_raw = payload.get("det_calib_init_bias", 0.0)
    det_calib_init_bias = tuple(float(x) for x in det_ib_raw) if isinstance(det_ib_raw, (list, tuple)) else float(det_ib_raw)
    img_lvls_raw = payload.get("image_levels", None)
    image_levels = [int(x) for x in img_lvls_raw] if img_lvls_raw is not None else None
    txt_lvls_raw = payload.get("text_levels", None)
    text_levels = [int(x) for x in txt_lvls_raw] if txt_lvls_raw is not None else None
    if payload.get("adaptive_anchor_release") and (
        payload.get("aar_gamma_min") != 0.25 or payload.get("aar_gamma_init") != 0.875
        or payload.get("arch_version") != "v13-N2-AAR-CLIP"
    ):
        raise ValueError("Invalid B1 anchor release metadata")
    model = SparseSubProtoCoPSACDCLIP(
        clip_model,
        tokenizer_fn=tokenize,
        arch_version=payload.get("arch_version"),
        adaptive_anchor_release=bool(payload.get("adaptive_anchor_release", False)),
        n_groups=int(payload.get("n_groups", 3)),
        use_vv_seg=bool(payload.get("use_vv_seg", False)),
        vv_mode=str(payload.get("vv_mode", "dual19")),
        image_levels=image_levels,
        text_levels=text_levels,
        image_adapt_weight=image_adapt_weight_val,
        dw_lora_rank=int(payload.get("dw_lora_rank", 32)),
        dw_lora_alpha=float(payload.get("dw_lora_alpha", 2.0)),
        dw_trust_mu=float(payload.get("dw_trust_mu", 1.0)),
        dw_max_w=float(payload.get("dw_max_w", 1.0)),
        smooth_dw_gate=bool(payload.get("smooth_dw_gate", False)),
        dw_groups=int(payload.get("dw_groups", 1)),
        dw_use_silu=bool(payload.get("dw_use_silu", True)),
        dw_use_bias=bool(payload.get("dw_use_bias", True)),
        dw_use_id=bool(payload.get("dw_use_id", True)),
        head_rank=int(payload.get("head_rank", 32)),
        head_nl_alpha=float(payload.get("head_nl_alpha", payload.get("head_nl_rank", 128))),
        head_nl_rank=int(payload.get("head_nl_rank", 128)),
        det_nl_rank=int(payload.get("det_nl_rank", 64)),
        det_nl_alpha=float(payload.get("det_nl_alpha", payload.get("det_nl_rank", 64))),
        seg_nl_act=str(payload.get("seg_nl_act", "leaky_relu")),
        det_nl_act=str(payload.get("det_nl_act", "leaky_relu")),
        head_nl_dropout=float(payload.get("head_nl_dropout", 0.0)),
        zero_head_ln_bias=bool(payload.get("zero_head_ln_bias", False)),
        smooth_head_gamma_w0=bool(payload.get("smooth_head_gamma_w0", False)),
        head_nl_negative_slope=float(payload.get("head_nl_negative_slope", 0.1)),
        stage_ln_clip_last_only=bool(payload.get("stage_ln_clip_last_only", False)),
        post_ln_head_mode=bool(payload.get("post_ln_head_mode", False)),
        seg_stage2_post_ln=bool(
            payload.get(
                "seg_stage2_post_ln",
                any("seg_proj.2.nl_raw_gate" in k for k in sd_ckpt) and not bool(payload.get("post_ln_head_mode", False)),
            )
        ),
        nl_gate_max=float(payload.get("nl_gate_max", 0.60)),
        nl_gate_init=float(payload.get("nl_gate_init", -1.1)),
        gamma_w0_inits=gamma_w0_inits,
        seg_gamma_w0_inits=seg_gamma_w0_inits,
        det_gamma_w0_inits=det_gamma_w0_inits,
        seg_gamma_w0_mins=seg_gamma_w0_mins,
        det_gamma_w0_mins=det_gamma_w0_mins,
        seg_gamma_w0_maxs=seg_gamma_w0_maxs,
        det_gamma_w0_maxs=det_gamma_w0_maxs,
        text_mode=str(payload.get("text_mode", "internal_lora_softprompt")),
        text_lora_rank=int(payload.get("text_lora_rank", 16)),
        text_adapt_weight=float(payload.get("text_adapt_weight", 0.15)),
        text_trust_mu=float(payload.get("text_trust_mu", 1.0)),
        text_max_w=float(payload.get("text_max_w", 1.0)),
        soft_prompt_ctx_len=int(payload.get("soft_prompt_ctx_len", 4)),
        text_align_rank=int(payload.get("text_align_rank", 16)),
        text_anchor_mode=str(payload.get("text_anchor_mode", "legacy")),
        text_anchor_hinge_diff=bool(payload.get("text_anchor_hinge_diff", False)),
        text_cone_margin=float(payload.get("text_cone_margin", 0.55)),
        text_gram_weight=float(payload.get("text_gram_weight", 0.0)),
        text_stage_uniform=bool(payload.get("text_stage_uniform", False)),
        hybrid_alpha_max=float(payload.get("hybrid_alpha_max", 0.20)),
        attn_dim=int(payload.get("attn_dim", 48)),
        scan_dim=int(payload.get("scan_dim", 24)),
        key_rank=int(payload.get("key_rank", 24)),
        attn_tau=float(payload.get("attn_tau", 2.0)),
        use_dcs=bool(payload.get("use_dcs", any("dcs_branches." in k for k in sd_ckpt))),
        shared_simplex=bool(payload.get("shared_simplex", False)),
        q_bias=bool(payload.get("q_bias", any("vision_text_q.0.bias" in k for k in sd_ckpt))),
        use_cosine_qk=bool(payload.get("use_cosine_qk", False)),
        center_qk_keys=bool(payload.get("center_qk_keys", False)),
        norm_before_dfg_fusion=bool(payload.get("norm_before_dfg_fusion", False)),
        proto_dim=int(payload.get("proto_dim", 16)),
        pruning_layers=pruning_layers,
        keep_ratios=(float(keep_eval[0]), float(keep_eval[1])),
        det_topk=int(payload.get("det_topk", 68)),
        det_logit_scale=float(payload.get("det_logit_scale", 1.0)),
        img_size=int(payload.get("img_size", IMG_SIZE)),
        decoder_mode=str(payload.get("decoder_mode", "stationary_multiscale")),
        blur_in_train=bool(payload.get("blur_in_train", False)),
        prob_space_smoothing=bool(payload.get("prob_space_smoothing", False)),
        decoder_bounded_gates=bool(payload.get("decoder_bounded_gates", False)),
        decoder_mid_kernel=int(payload.get("decoder_mid_kernel", 7)),
        decoder_mid_sigma=float(payload.get("decoder_mid_sigma", 1.0)),
        train_blur_fine_only=bool(payload.get("train_blur_fine_only", False)),
        unit_axis_seg_head=bool(payload.get("unit_axis_seg_head", any(k.startswith("seg_logit_calib.") for k in sd_ckpt))),
        ortho_seg_diff=bool(payload.get("ortho_seg_diff", False)),
        use_seg_prior_bias=bool(payload.get("use_seg_prior_bias", any(k == "seg_prior_bias" for k in sd_ckpt))),
        unit_axis_eps_delta=float(payload.get("unit_axis_eps_delta", 0.0)),
        smooth_calib_bounds=bool(payload.get("smooth_calib_bounds", False)),
        seg_calib_init_scale=float(payload.get("seg_calib_init_scale", 5.0)),
        seg_calib_init_bias=seg_calib_init_bias,
        seg_calib_min_scale=float(payload.get("seg_calib_min_scale", 1.0)),
        seg_calib_max_scale=float(payload.get("seg_calib_max_scale", 20.0)),
        seg_calib_min_bias=float(payload.get("seg_calib_min_bias", -1.0)),
        seg_calib_max_bias=float(payload.get("seg_calib_max_bias", 4.0)),
        seg_calib_threshold_centered=bool(payload.get("seg_calib_threshold_centered", False)),
        unit_axis_det_head=bool(payload.get("unit_axis_det_head", any(k.startswith("det_logit_calib.") for k in sd_ckpt))),
        ortho_det_diff=bool(payload.get("ortho_det_diff", False)),
        det_calib_init_scale=float(payload.get("det_calib_init_scale", 4.5)),
        det_calib_init_bias=det_calib_init_bias,
        det_calib_min_scale=float(payload.get("det_calib_min_scale", 1.0)),
        det_calib_max_scale=float(payload.get("det_calib_max_scale", 10.0)),
        det_calib_min_bias=float(payload.get("det_calib_min_bias", -3.0)),
        det_calib_max_bias=float(payload.get("det_calib_max_bias", 3.0)),
        det_calib_threshold_centered=bool(payload.get("det_calib_threshold_centered", False)),
        det_gem_beta_max=float(payload.get("det_gem_beta_max", 0.12)),
        det_gem_beta_shift=float(payload.get("det_gem_beta_shift", 1.0)),
        det_seg_attn_tau=float(payload.get("det_seg_attn_tau", 0.0)),
        det_gem_on_seg=bool(payload.get("det_gem_on_seg", False)),
        det_tri_evidence=bool(payload.get("det_tri_evidence", any(k.startswith("det_tri_cls_calib.") for k in sd_ckpt))),
        det_tri_weights=tuple(float(x) for x in payload.get("det_tri_weights", (0.35, 0.35, 0.30))),
        det_seg_peak_fusion=bool(payload.get("det_seg_peak_fusion", False)),
        det_seg_peak_weight=float(payload.get("det_seg_peak_weight", 0.35)),
        det_seg_peak_center=float(payload.get("det_seg_peak_center", 0.5)),
        det_seg_peak_scale=float(payload.get("det_seg_peak_scale", 3.0)),
        use_peer_centering=bool(payload.get("use_peer_centering", False)),
        peer_centering_weight=float(payload.get("peer_centering_weight", 0.50)),
        peer_topk=int(payload.get("peer_topk", 16)),
        peer_excl_radius=int(payload.get("peer_excl_radius", 6)),
        peer_sim_thresh=float(payload.get("peer_sim_thresh", 0.80)),
        peer_sim_temp=float(payload.get("peer_sim_temp", 0.05)),
        peer_mode=str(payload.get("peer_mode", "mean")),
        propagate_merged_bg=bool(payload.get("propagate_merged_bg", True)),
        n_bg_clusters=int(payload.get("n_bg_clusters", DEFAULT_N_BG_CLUSTERS)),
        bg_cluster_mode=str(payload.get("bg_cluster_mode", DEFAULT_BG_CLUSTER_MODE)),
        t0_mode=str(payload.get("t0_mode", "clip_proj")),
        use_protocops=bool(payload.get("use_protocops", False)),
        shuffle_protocops_delta=bool(payload.get("shuffle_protocops_delta", False)),
        mask_sinks_in_sparse_attn=bool(payload.get("mask_sinks_in_sparse_attn", False)),
        use_vlad=bool(payload.get("use_vlad", False)),
        num_sinks=int(payload.get("num_sinks", 4)),
        sink_ratio_threshold=payload.get("sink_ratio_threshold", SINK_RATIO_THRESHOLD),
        sink_neighbor_ratio=float(payload.get("sink_neighbor_ratio", SINK_NEIGHBOR_RATIO_THRESHOLD)),
        max_sinks=int(payload.get("max_sinks", SINK_MAX_COUNT)),
        boq_num_queries=int(payload.get("boq_num_queries", 0)),
        boq_dim=int(payload.get("boq_dim", 8)),
    ).to(device)
    if model.lite_protocops is not None and "alpha_current" in payload:
        model.lite_protocops.set_alpha(float(payload["alpha_current"]))
    if model.internal_text is not None and "hybrid_alpha_current" in payload:
        model.internal_text.set_hybrid_alpha(float(payload["hybrid_alpha_current"]))
    if "dfg_beta_current" in payload:
        model.attn_gateway.set_dfg_beta(float(payload["dfg_beta_current"]))
    model.eval()
    model.load_adapter_state_dict(payload["state_dict"], strict=True)
    return model, payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate SparseSub-ProtoCoPS-ACD-CLIP (benchmark_exact, stride=1).")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source_dataset", type=str, default=None, help="Optional assertion matching ckpt source_dataset")
    parser.add_argument("--target_dataset", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--score_rule", type=str, default="cls_only", choices=["cls_only", "hybrid", "industrial"])
    parser.add_argument("--save_predictions_path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=PRIMARY_SEED)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp_dtype", type=str, default="fp16", choices=["fp16", "bf16"])
    parser.add_argument("--skip_holdout_cohorts", action="store_true")
    add_eval_overrides(parser)
    args = parser.parse_args()

    seed_everything(args.seed, NUM_THREADS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload = load_model_from_checkpoint(
        args.checkpoint,
        target_dataset=args.target_dataset,
        cli_source_dataset=args.source_dataset,
        device=device,
    )
    res = evaluate_dataset(
        model,
        args.target_dataset,
        source_dataset=str(payload["source_dataset"]),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        score_rule=args.score_rule,
        keep_ratios=tuple(payload.get("keep_ratios_eval", DEFAULT_KEEP_RATIOS)),
        save_predictions_path=args.save_predictions_path,
        amp=bool(args.amp),
        amp_dtype=str(args.amp_dtype),
        skip_holdout_cohorts=bool(args.skip_holdout_cohorts),
        eval_decoder_mode=args.eval_decoder_mode,
        also_eval_domain_agnostic=args.also_eval_domain_agnostic,
        override_peer_centering=args.override_peer_centering,
        override_peer_mode=args.override_peer_mode,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
