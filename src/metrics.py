"""Disk-spooled exact binary metrics (benchmark_exact, stride=1), fast exact AUPRO, ECE, and Seed/Cluster Bootstrap."""

from __future__ import annotations

import gc
import math
import mmap
import shutil
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from scipy.ndimage import label as cc_label
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import BOOTSTRAP_RESAMPLES, PRIMARY_SEED

METRIC_CHUNK_SIZE = 1_000_000


def _close_memmap(array: np.memmap | None) -> None:
    if array is not None:
        mapping = getattr(array, "_mmap", None)
        if mapping is not None:
            mapping.close()


def _drop_memmap_pages(array: np.memmap | None) -> None:
    if array is None:
        return
    mapping = getattr(array, "_mmap", None)
    advise = getattr(mapping, "madvise", None)
    if callable(advise) and hasattr(mmap, "MADV_DONTNEED"):
        try:
            advise(mmap.MADV_DONTNEED)
        except (OSError, ValueError):
            pass


def _iter_packed_group_chunks(
    keys: np.ndarray,
    *,
    descending: bool,
    chunk_size: int,
):
    if chunk_size <= 0:
        raise ValueError("metric chunk_size must be positive")
    count = int(keys.size)
    pending_code = None
    pending_start = pending_positive = pending_size = None
    for traversal_start in range(0, count, chunk_size):
        if descending:
            chunk_end = count - traversal_start
            chunk_start = max(0, chunk_end - chunk_size)
            chunk_keys = np.asarray(keys[chunk_start:chunk_end])[::-1]
        else:
            chunk_start = traversal_start
            chunk_end = min(count, chunk_start + chunk_size)
            chunk_keys = np.asarray(keys[chunk_start:chunk_end])
        codes = chunk_keys >> np.uint64(1)
        labels = (chunk_keys & np.uint64(1)).astype(np.int64, copy=False)
        breaks = np.flatnonzero(codes[1:] != codes[:-1]) + 1
        starts = np.empty(breaks.size + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = breaks
        sizes = np.diff(np.append(starts, chunk_keys.size)).astype(np.int64)
        positives = np.add.reduceat(labels, starts, dtype=np.int64).astype(np.float64)
        starts = starts + traversal_start
        group_codes = codes[np.concatenate(([0], breaks))]

        if pending_code is not None:
            if group_codes[0] == pending_code:
                positives[0] += float(pending_positive)
                sizes[0] += int(pending_size)
                starts[0] = int(pending_start)
            else:
                yield (
                    np.asarray([pending_start], dtype=np.int64),
                    np.asarray([pending_positive], dtype=np.float64),
                    np.asarray([pending_size], dtype=np.int64),
                )
            pending_code = None
        if sizes.size > 1:
            yield starts[:-1], positives[:-1], sizes[:-1]
        pending_code = group_codes[-1]
        pending_start = int(starts[-1])
        pending_positive = float(positives[-1])
        pending_size = int(sizes[-1])
    if pending_code is not None:
        yield (
            np.asarray([pending_start], dtype=np.int64),
            np.asarray([pending_positive], dtype=np.float64),
            np.asarray([pending_size], dtype=np.int64),
        )


def _metrics_from_group_iterators(ascending_groups, descending_groups, *, positives: int, total: int):
    negatives = float(total - int(positives))
    negative_seen = 0.0
    pair_count = 0.0
    for _, group_positives, group_sizes in ascending_groups:
        sizes = group_sizes.astype(np.float64, copy=False)
        negatives_in_group = sizes - group_positives
        negative_before = negative_seen + np.cumsum(negatives_in_group) - negatives_in_group
        pair_count += float(np.sum(
            group_positives * (negative_before + 0.5 * negatives_in_group),
            dtype=np.float64,
        ))
        negative_seen += float(np.sum(negatives_in_group, dtype=np.float64))
    auroc = pair_count / (positives * negatives)

    true_positive = 0.0
    seen = 0.0
    previous_recall = 0.0
    average_precision = 0.0
    for _, group_positives, group_sizes in descending_groups:
        cumulative_positive = true_positive + np.cumsum(group_positives, dtype=np.float64)
        cumulative_seen = seen + np.cumsum(group_sizes, dtype=np.float64)
        recalls = cumulative_positive / positives
        previous_recalls = np.empty_like(recalls)
        previous_recalls[0] = previous_recall
        if recalls.size > 1:
            previous_recalls[1:] = recalls[:-1]
        precisions = cumulative_positive / cumulative_seen
        average_precision += float(np.sum(
            (recalls - previous_recalls) * precisions,
            dtype=np.float64,
        ))
        true_positive = float(cumulative_positive[-1])
        seen = float(cumulative_seen[-1])
        previous_recall = float(recalls[-1])
    return float(auroc), float(average_precision)


def exact_binary_metrics_from_files(
    score_path: str | Path,
    label_path: str | Path,
    pixel_count: int,
    *,
    workspace: str | Path,
    allow_undefined: bool = False,
    chunk_size: int = METRIC_CHUNK_SIZE,
) -> tuple[float | None, float | None]:
    count = int(pixel_count)
    if count <= 0:
        raise ValueError("pixel_count must be positive")
    chunk = int(chunk_size)
    score_file = Path(score_path)
    label_file = Path(label_path)
    if score_file.stat().st_size != count * np.dtype(np.float32).itemsize:
        raise ValueError("invalid score spool size")
    if label_file.stat().st_size != count * np.dtype(np.uint8).itemsize:
        raise ValueError("invalid label spool size")
    workspace_path = Path(workspace)
    workspace_path.mkdir(parents=True, exist_ok=True)
    key_path = workspace_path / "pixel_order.uint64"
    scores = labels = keys = None
    try:
        scores = np.memmap(score_file, dtype=np.float32, mode="r", shape=(count,))
        labels = np.memmap(label_file, dtype=np.uint8, mode="r", shape=(count,))
        keys = np.memmap(key_path, dtype=np.uint64, mode="w+", shape=(count,))
        positives = 0
        for start in range(0, count, chunk):
            end = min(count, start + chunk)
            score_chunk = np.asarray(scores[start:end])
            label_chunk = np.asarray(labels[start:end])
            if not np.isfinite(score_chunk).all():
                raise ValueError("metric scores must be finite")
            if not np.isin(label_chunk, (0, 1)).all():
                raise ValueError("binary labels must be 0/1")
            positives += int(label_chunk.sum(dtype=np.int64))
            bits = score_chunk.view(np.uint32).copy()
            bits[score_chunk == 0] = 0
            sign = bits >> np.uint32(31)
            flip = np.where(sign != 0, np.uint32(0xFFFFFFFF), np.uint32(0x80000000))
            ordered = bits ^ flip
            keys[start:end] = (ordered.astype(np.uint64) << np.uint64(1)) | label_chunk.astype(np.uint64)
            _drop_memmap_pages(scores)
            _drop_memmap_pages(labels)
            if start // chunk % 32 == 31:
                keys.flush()
                _drop_memmap_pages(keys)
        if positives == 0 or positives == count:
            if allow_undefined:
                return None, None
            raise ValueError("binary metric requires both positive and negative labels")
        keys.flush()
        _drop_memmap_pages(scores)
        _drop_memmap_pages(labels)
        _drop_memmap_pages(keys)
        _close_memmap(scores)
        _close_memmap(labels)
        _close_memmap(keys)
        scores = labels = keys = None
        gc.collect()
        keys = np.memmap(key_path, dtype=np.uint64, mode="r+", shape=(count,))
        keys.sort(kind="quicksort")
        keys.flush()
        return _metrics_from_group_iterators(
            _iter_packed_group_chunks(keys, descending=False, chunk_size=chunk),
            _iter_packed_group_chunks(keys, descending=True, chunk_size=chunk),
            positives=positives,
            total=count,
        )
    finally:
        _close_memmap(scores)
        _close_memmap(labels)
        _close_memmap(keys)
        scores = labels = keys = None
        gc.collect()
        if key_path.exists() or key_path.is_symlink():
            key_path.unlink()


class ExactBinaryAccumulator:
    """Append float32 scores and uint8 labels to disk without retaining full arrays in RAM."""

    def __init__(self, root: str | Path, *, allow_undefined: bool = False):
        self.root = Path(root)
        self.allow_undefined = bool(allow_undefined)
        if self.root.exists() or self.root.is_symlink():
            if self.root.is_symlink() or not self.root.is_dir():
                raise ValueError(f"refusing to replace non-directory metric spool: {self.root}")
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.score_path = self.root / "pixel_scores.float32"
        self.label_path = self.root / "pixel_labels.uint8"
        self.pixel_count = 0

    def update(self, scores, labels) -> None:
        if torch.is_tensor(scores):
            scores_np = np.ascontiguousarray(scores.detach().float().cpu().numpy().reshape(-1), dtype=np.float32)
        else:
            scores_np = np.ascontiguousarray(np.asarray(scores, dtype=np.float32).reshape(-1), dtype=np.float32)
        if torch.is_tensor(labels):
            labels_np = np.ascontiguousarray(labels.detach().to(torch.uint8).cpu().numpy().reshape(-1), dtype=np.uint8)
        else:
            labels_np = np.ascontiguousarray((np.asarray(labels) > 0).astype(np.uint8).reshape(-1), dtype=np.uint8)

        if scores_np.shape != labels_np.shape or scores_np.size == 0:
            raise ValueError("pixel score/label shapes must match and be non-empty")
        if not np.isfinite(scores_np).all() or not np.isin(labels_np, (0, 1)).all():
            raise ValueError("pixel spool contains non-finite scores or non-binary labels")
        with self.score_path.open("ab") as handle:
            scores_np.tofile(handle)
        with self.label_path.open("ab") as handle:
            labels_np.tofile(handle)
        self.pixel_count += int(scores_np.size)

    def compute(self) -> tuple[float | None, float | None]:
        return exact_binary_metrics_from_files(
            self.score_path,
            self.label_path,
            self.pixel_count,
            workspace=self.root / "sort_workspace",
            allow_undefined=self.allow_undefined,
        )

    def cleanup(self) -> None:
        if self.root.exists() or self.root.is_symlink():
            if self.root.is_symlink() or not self.root.is_dir():
                raise ValueError(f"refusing to remove non-directory metric spool: {self.root}")
            shutil.rmtree(self.root)


def _integrate_pro_curve(fprs: np.ndarray, pros: np.ndarray, max_fpr: float) -> float:
    """Integrate PRO(FPR) from FPR=0 to fixed max_fpr (e.g., 0.30) and divide by max_fpr."""
    # fprs and pros correspond to descending thresholds (starting from highest threshold)
    pts_x = [0.0]
    pts_y = [0.0]
    for fx, py in zip(fprs.tolist(), pros.tolist()):
        pts_x.append(float(fx))
        pts_y.append(float(py))

    x = np.asarray(pts_x, dtype=np.float64)
    y = np.asarray(pts_y, dtype=np.float64)

    # Clip/interpolate cleanly at fixed max_fpr
    limit = float(max_fpr)
    if limit <= 0.0:
        return 0.0

    # Ensure strictly non-decreasing FPR sequence (already monotonic for descending thresholds)
    inside = x <= limit
    x_clip = x[inside].tolist()
    y_clip = y[inside].tolist()
    if x[-1] > limit:
        first_above = int(np.argmax(x > limit))
        x0, x1 = float(x[first_above - 1]), float(x[first_above])
        y0, y1 = float(y[first_above - 1]), float(y[first_above])
        if x1 > x0:
            y_interp = y0 + (limit - x0) * (y1 - y0) / (x1 - x0)
        else:
            y_interp = y1
        x_clip.append(limit)
        y_clip.append(y_interp)
    elif x_clip[-1] < limit:
        x_clip.append(limit)
        y_clip.append(y_clip[-1])

    area = float(np.trapezoid(np.asarray(y_clip, dtype=np.float64), np.asarray(x_clip, dtype=np.float64)))
    return float(area / limit)


def _find_tail_floor(bg_src: np.ndarray, bg_count: int, max_fpr: float, chunk_size: int) -> np.float32:
    """Return a float32 threshold whose upper tail contains >= max_fpr (+ margin) background pixels."""
    k_cap = min(int(bg_count), max(1, int(math.ceil(bg_count * (float(max_fpr) + 0.002))) + 2))
    if bg_count <= 20_000_000:
        bg_arr = np.asarray(bg_src, dtype=np.float32)
        k_idx = max(0, bg_count - k_cap)
        return np.float32(np.partition(bg_arr, k_idx)[k_idx])

    bg_min = float("inf")
    bg_max = float("-inf")
    for s in range(0, bg_count, chunk_size):
        e = min(bg_count, s + chunk_size)
        ch = np.asarray(bg_src[s:e], dtype=np.float32)
        bg_min = min(bg_min, float(ch.min()))
        bg_max = max(bg_max, float(ch.max()))
    if bg_max <= bg_min:
        return np.float32(bg_min)

    n_bins = 4096
    hist = np.zeros(n_bins, dtype=np.int64)
    scale = (n_bins - 1) / (bg_max - bg_min)
    for s in range(0, bg_count, chunk_size):
        e = min(bg_count, s + chunk_size)
        ch = np.asarray(bg_src[s:e], dtype=np.float32)
        bins = np.clip(((ch - bg_min) * scale).astype(np.int64), 0, n_bins - 1)
        hist += np.bincount(bins, minlength=n_bins)

    cum = 0
    chosen_bin = 0
    for b in range(n_bins - 1, -1, -1):
        cum += int(hist[b])
        if cum >= k_cap:
            chosen_bin = b
            break
    thr_est = bg_min + (float(chosen_bin) / scale)
    return np.float32(np.nextafter(np.float32(thr_est), np.float32("-inf")))


def _compute_pro_from_sources(
    bg_src: np.ndarray,
    bg_count: int,
    pos_s_src: np.ndarray,
    pos_w_src: np.ndarray,
    pos_count: int,
    num_regions: int,
    *,
    max_fpr: float = 0.30,
    num_thresholds: int = 1024,
    chunk_size: int = METRIC_CHUNK_SIZE,
) -> float:
    """Exact tail-transition AUPRO up to fixed max_fpr, with bounded-RAM streaming for Brain-scale inputs."""
    if num_regions == 0 or pos_count == 0:
        return 0.0
    if bg_count == 0:
        raise ValueError("PRO requires negative pixels")

    total = int(bg_count) + int(pos_count)
    if total <= 500_000:
        bg_arr = np.asarray(bg_src, dtype=np.float32)
        ps_arr = np.asarray(pos_s_src, dtype=np.float32)
        pw_arr = np.asarray(pos_w_src, dtype=np.float64)
        asc_thrs = np.unique(np.concatenate([bg_arr, ps_arr]))
        n_t = int(asc_thrs.size)
        bg_hist = np.bincount(np.searchsorted(asc_thrs, bg_arr, side="right"), minlength=n_t + 1)
        pos_hist = np.bincount(np.searchsorted(asc_thrs, ps_arr, side="right"), weights=pw_arr, minlength=n_t + 1)
        bg_rcum = np.cumsum(bg_hist[::-1])[::-1]
        pos_rcum = np.cumsum(pos_hist[::-1])[::-1]
        fprs = (bg_rcum[1:][::-1]).astype(np.float64) / float(bg_count)
        pros = (pos_rcum[1:][::-1]).astype(np.float64) / float(num_regions)
        return _integrate_pro_curve(fprs, pros, float(max_fpr))

    thr_floor = _find_tail_floor(bg_src, bg_count, float(max_fpr), chunk_size)

    # Extract active tail elements (>= thr_floor) within safe RAM limits
    bg_tail_chunks: list[np.ndarray] = []
    bg_tail_count = 0
    bg_over_cap = False
    for s in range(0, bg_count, chunk_size):
        e = min(bg_count, s + chunk_size)
        ch = np.asarray(bg_src[s:e], dtype=np.float32)
        hi = ch[ch >= thr_floor]
        bg_tail_count += int(hi.size)
        if not bg_over_cap:
            if bg_tail_count <= 10_000_000:
                if hi.size:
                    bg_tail_chunks.append(hi)
            else:
                bg_tail_chunks.clear()
                bg_over_cap = True

    pos_tail_chunks: list[np.ndarray] = []
    pos_w_tail_chunks: list[np.ndarray] = []
    pos_tail_count = 0
    pos_over_cap = False
    for s in range(0, pos_count, chunk_size):
        e = min(pos_count, s + chunk_size)
        ps_ch = np.asarray(pos_s_src[s:e], dtype=np.float32)
        mask_hi = ps_ch >= thr_floor
        n_hi = int(mask_hi.sum())
        pos_tail_count += n_hi
        if not pos_over_cap and n_hi > 0:
            if pos_tail_count <= 2_000_000:
                pos_tail_chunks.append(ps_ch[mask_hi])
                pos_w_tail_chunks.append(np.asarray(pos_w_src[s:e], dtype=np.float64)[mask_hi])
            else:
                pos_tail_chunks.clear()
                pos_w_tail_chunks.clear()
                pos_over_cap = True

    if pos_tail_count == 0:
        return 0.0

    # Safety: if thr_floor tail ever holds fewer than max_fpr due to discrete ties, fall back to global stream
    use_tail_filter = (bg_tail_count / float(bg_count)) >= min(0.9999, float(max_fpr))
    n_bg_below = (bg_count - bg_tail_count) if use_tail_filter else 0

    if use_tail_filter and not bg_over_cap and not pos_over_cap:
        bg_tail = np.concatenate(bg_tail_chunks) if bg_tail_chunks else np.empty(0, dtype=np.float32)
        pos_tail = np.concatenate(pos_tail_chunks) if pos_tail_chunks else np.empty(0, dtype=np.float32)
        pos_w_tail = np.concatenate(pos_w_tail_chunks) if pos_w_tail_chunks else np.empty(0, dtype=np.float64)
        g = np.sort(bg_tail)
        p_uniq = np.unique(pos_tail)
        n_g = int(g.size)
        if p_uniq.size <= 1_000_000 and n_g > 0:
            # Exact transition thresholds: every positive threshold & bracketing background points
            k_l = np.searchsorted(g, p_uniq, side="left")
            k_r = np.searchsorted(g, p_uniq, side="right")
            asc_thrs = np.unique(
                np.concatenate([
                    p_uniq,
                    g[np.maximum(k_l - 1, 0)],
                    g[np.minimum(k_l, n_g - 1)],
                    g[np.minimum(k_r, n_g - 1)],
                    g[[0, n_g - 1]],
                ])
            )
        else:
            n_q = max(int(num_thresholds), 8192)
            bg_q = np.quantile(g, np.linspace(0.0, 1.0, n_q)) if n_g > 0 else np.empty(0, dtype=np.float32)
            pos_q = np.quantile(p_uniq, np.linspace(0.0, 1.0, n_q))
            asc_thrs = np.unique(np.concatenate([bg_q, pos_q]).astype(np.float32))

        n_t = int(asc_thrs.size)
        bg_hist = np.bincount(np.searchsorted(asc_thrs, g, side="right"), minlength=n_t + 1).astype(np.int64)
        if n_bg_below > 0:
            bg_hist[0] += n_bg_below
        pos_hist = np.bincount(
            np.searchsorted(asc_thrs, pos_tail, side="right"),
            weights=pos_w_tail,
            minlength=n_t + 1,
        )
    else:
        # Ultra-large tail (e.g., Brain ~300M tail): chunk-stream dense tail grid
        n_q = max(int(num_thresholds), 8192)
        bg_step = max(1, bg_count // 1_000_000)
        bg_sample = np.asarray(bg_src[::bg_step], dtype=np.float32)
        pos_step = max(1, pos_count // 500_000)
        pos_sample = np.asarray(pos_s_src[::pos_step], dtype=np.float32)
        tail_lo = max(0.0, 1.0 - min(1.0, float(max_fpr) + 0.02))
        bg_q = np.quantile(bg_sample, np.linspace(tail_lo, 1.0, n_q))
        pos_q = np.quantile(pos_sample, np.linspace(0.0, 1.0, n_q))
        asc_thrs = np.unique(np.concatenate([bg_q, pos_q]).astype(np.float32))
        if use_tail_filter:
            asc_thrs = asc_thrs[asc_thrs >= thr_floor]
            if asc_thrs.size == 0 or asc_thrs[0] > thr_floor:
                asc_thrs = np.unique(np.concatenate([np.array([thr_floor], dtype=np.float32), asc_thrs]))
        n_t = int(asc_thrs.size)
        bg_hist = np.zeros(n_t + 1, dtype=np.int64)
        for s in range(0, bg_count, chunk_size):
            e = min(bg_count, s + chunk_size)
            ch = np.asarray(bg_src[s:e], dtype=np.float32)
            if use_tail_filter:
                hi = ch[ch >= thr_floor]
                bg_hist[0] += int(ch.size - hi.size)
                ch_eval = hi
            else:
                ch_eval = ch
            if ch_eval.size:
                bg_hist += np.bincount(np.searchsorted(asc_thrs, ch_eval, side="right"), minlength=n_t + 1)
        pos_hist = np.zeros(n_t + 1, dtype=np.float64)
        for s in range(0, pos_count, chunk_size):
            e = min(pos_count, s + chunk_size)
            idx = np.searchsorted(asc_thrs, np.asarray(pos_s_src[s:e], dtype=np.float32), side="right")
            pos_hist += np.bincount(idx, weights=np.asarray(pos_w_src[s:e], dtype=np.float64), minlength=n_t + 1)

    bg_rcum = np.cumsum(bg_hist[::-1])[::-1]
    pos_rcum = np.cumsum(pos_hist[::-1])[::-1]
    fprs = (bg_rcum[1:][::-1]).astype(np.float64) / float(bg_count)
    pros = (pos_rcum[1:][::-1]).astype(np.float64) / float(num_regions)
    return _integrate_pro_curve(fprs, pros, float(max_fpr))


class StreamingPROAccumulator:
    """Disk-spooled fast Per-Region Overlap (AUPRO up to fixed FPR=0.30) accumulator."""

    def __init__(self, root: str | Path, *, max_fpr: float = 0.30, num_thresholds: int = 1024):
        self.root = Path(root)
        self.max_fpr = float(max_fpr)
        self.num_thresholds = int(num_thresholds)
        if self.root.exists() or self.root.is_symlink():
            if self.root.is_symlink() or not self.root.is_dir():
                raise ValueError(f"refusing to replace non-directory PRO spool: {self.root}")
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.bg_path = self.root / "pro_bg_scores.float32"
        self.pos_score_path = self.root / "pro_pos_scores.float32"
        self.pos_weight_path = self.root / "pro_pos_weights.float64"
        self.bg_count = 0
        self.pos_count = 0
        self.num_regions = 0

    def update(self, score_maps, gt_masks) -> None:
        if torch.is_tensor(score_maps):
            preds = score_maps.detach().float().cpu().numpy()
        else:
            preds = np.asarray(score_maps, dtype=np.float32)
        if torch.is_tensor(gt_masks):
            masks = (gt_masks.detach().cpu().numpy() > 0).astype(np.uint8)
        else:
            masks = (np.asarray(gt_masks) > 0).astype(np.uint8)

        if preds.ndim == 2:
            preds = preds[None, ...]
            masks = masks[None, ...]
        if preds.shape != masks.shape:
            raise ValueError(f"Shape mismatch between score_maps {preds.shape} and gt_masks {masks.shape}")

        bg_chunks = []
        pos_s_chunks = []
        pos_w_chunks = []
        for idx in range(preds.shape[0]):
            pred_i = preds[idx]
            mask_i = masks[idx]
            bg_i = np.ascontiguousarray(pred_i[mask_i == 0], dtype=np.float32)
            if bg_i.size > 0:
                bg_chunks.append(bg_i)
            if mask_i.any():
                labeled, n_cc = cc_label(mask_i)
                if n_cc > 0:
                    pos_idx = labeled > 0
                    cc_ids = labeled[pos_idx]
                    counts = np.bincount(cc_ids)
                    weights = (1.0 / counts[cc_ids]).astype(np.float64)
                    pos_s_chunks.append(np.ascontiguousarray(pred_i[pos_idx], dtype=np.float32))
                    pos_w_chunks.append(weights)
                    self.num_regions += int(n_cc)

        if bg_chunks:
            bg_arr = np.concatenate(bg_chunks, axis=0)
            with self.bg_path.open("ab") as f:
                bg_arr.tofile(f)
            self.bg_count += int(bg_arr.size)
        if pos_s_chunks:
            ps_arr = np.concatenate(pos_s_chunks, axis=0)
            pw_arr = np.concatenate(pos_w_chunks, axis=0)
            with self.pos_score_path.open("ab") as f:
                ps_arr.tofile(f)
            with self.pos_weight_path.open("ab") as f:
                pw_arr.tofile(f)
            self.pos_count += int(ps_arr.size)

    def compute(self) -> float:
        if self.num_regions == 0 or self.pos_count == 0:
            return 0.0
        if self.bg_count == 0:
            raise ValueError("PRO requires negative pixels")

        bg_mm = np.memmap(self.bg_path, dtype=np.float32, mode="r", shape=(self.bg_count,))
        pos_s_mm = np.memmap(self.pos_score_path, dtype=np.float32, mode="r", shape=(self.pos_count,))
        pos_w_mm = np.memmap(self.pos_weight_path, dtype=np.float64, mode="r", shape=(self.pos_count,))
        try:
            return _compute_pro_from_sources(
                bg_mm,
                self.bg_count,
                pos_s_mm,
                pos_w_mm,
                self.pos_count,
                self.num_regions,
                max_fpr=float(self.max_fpr),
                num_thresholds=int(self.num_thresholds),
            )
        finally:
            _close_memmap(bg_mm)
            _close_memmap(pos_s_mm)
            _close_memmap(pos_w_mm)
            bg_mm = pos_s_mm = pos_w_mm = None
            gc.collect()

    def cleanup(self) -> None:
        if self.root.exists() or self.root.is_symlink():
            if self.root.is_symlink() or not self.root.is_dir():
                raise ValueError(f"refusing to remove non-directory PRO spool: {self.root}")
            shutil.rmtree(self.root)


def compute_exact_auroc_ap(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    metric_thresholds: None = None,
    pixel_stride: int = 1,
) -> tuple[float, float]:
    """Compute exact full-resolution AUROC and AP (metric_thresholds=None, pixel_stride=1)."""
    if metric_thresholds is not None:
        raise ValueError(f"metric_thresholds must be None in benchmark_exact, got {metric_thresholds!r}")
    if int(pixel_stride) != 1:
        raise ValueError(f"pixel_stride must be 1 in benchmark_exact, got {pixel_stride!r}")

    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.uint8).reshape(-1)
    if s.size != y.size or s.size == 0:
        raise ValueError("scores and labels must be non-empty with identical length")
    if not np.isfinite(s).all():
        raise ValueError("scores contain non-finite values")
    positives = int(y.sum())
    if positives == 0 or positives == y.size:
        raise ValueError("exact binary metric requires both positive and negative entries")

    auroc = float(roc_auc_score(y, s))
    ap = float(average_precision_score(y, s))
    return auroc, ap


def compute_exact_ap(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    metric_thresholds: None = None,
    pixel_stride: int = 1,
) -> float:
    """Compute exact full-resolution Average Precision without redundant AUROC sort."""
    if metric_thresholds is not None:
        raise ValueError(f"metric_thresholds must be None in benchmark_exact, got {metric_thresholds!r}")
    if int(pixel_stride) != 1:
        raise ValueError(f"pixel_stride must be 1 in benchmark_exact, got {pixel_stride!r}")

    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.uint8).reshape(-1)
    if s.size != y.size or s.size == 0:
        raise ValueError("scores and labels must be non-empty with identical length")
    if not np.isfinite(s).all():
        raise ValueError("scores contain non-finite values")
    positives = int(y.sum())
    if positives == 0 or positives == y.size:
        raise ValueError("exact binary metric requires both positive and negative entries")

    return float(average_precision_score(y, s))


def compute_pro_score(
    score_maps: np.ndarray,
    gt_masks: np.ndarray,
    *,
    max_fpr: float = 0.30,
    num_thresholds: int = 1024,
) -> float:
    """Fast vectorized exact-oracle Per-Region Overlap (AUPRO integrated up to fixed FPR=0.30)."""
    preds = np.asarray(score_maps, dtype=np.float32)
    masks = (np.asarray(gt_masks) > 0).astype(np.uint8)
    if preds.ndim == 2:
        preds = preds[None, ...]
        masks = masks[None, ...]
    if preds.shape != masks.shape:
        raise ValueError(f"Shape mismatch between score_maps {preds.shape} and gt_masks {masks.shape}")

    bg_scores = preds[masks == 0]
    if bg_scores.size == 0:
        raise ValueError("PRO requires negative pixels")

    pos_scores_list = []
    pos_weights_list = []
    num_regions = 0
    for img_idx in range(masks.shape[0]):
        mask_i = masks[img_idx]
        if not mask_i.any():
            continue
        labeled, num_cc = cc_label(mask_i)
        if num_cc > 0:
            pos_idx = labeled > 0
            cc_ids = labeled[pos_idx]
            counts = np.bincount(cc_ids)
            pos_scores_list.append(preds[img_idx][pos_idx])
            pos_weights_list.append((1.0 / counts[cc_ids]).astype(np.float64))
            num_regions += int(num_cc)

    if num_regions == 0:
        return 0.0

    pos_scores = np.concatenate(pos_scores_list, axis=0)
    pos_weights = np.concatenate(pos_weights_list, axis=0)
    return _compute_pro_from_sources(
        bg_scores,
        int(bg_scores.size),
        pos_scores,
        pos_weights,
        int(pos_scores.size),
        num_regions,
        max_fpr=float(max_fpr),
        num_thresholds=int(num_thresholds),
    )


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) over probability predictions in [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if p.size != y.size or p.size == 0:
        raise ValueError("probs and labels must be non-empty with identical length")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(p.size)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / total) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def extract_cluster_id(dataset_name: str, image_path: str, class_name: str | None = None) -> str:
    """Deterministic cluster ID: slice-prefix on medical volumes, unique path+class on multi-class datasets."""
    p = Path(image_path)
    stem = p.stem
    if dataset_name in ("Brain", "Liver", "Retina"):
        return stem.split("_")[0]
    if str(dataset_name).startswith("Colon_"):
        return stem
    rel_no_ext = p.with_suffix("").as_posix()
    if class_name and not rel_no_ext.startswith(f"{class_name}/"):
        return f"{class_name}/{rel_no_ext}"
    return rel_no_ext


PIXEL_HIST_BINS: int = 2048


def compute_pixel_score_histograms(
    score_map: np.ndarray,
    gt_mask: np.ndarray,
    n_bins: int = PIXEL_HIST_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """Summarize one image's pixel scores [0, 1] into compact int32 pos/neg histograms for exact dataset AP bootstrap."""
    s = np.clip(np.asarray(score_map, dtype=np.float32).reshape(-1), 0.0, 1.0)
    y = np.asarray(gt_mask).reshape(-1) > 0
    nb = int(n_bins)
    bins = np.clip(np.rint(s * float(nb - 1)).astype(np.int64), 0, nb - 1)
    pos_hist = np.bincount(bins[y], minlength=nb).astype(np.int32)
    neg_hist = np.bincount(bins[~y], minlength=nb).astype(np.int32)
    return pos_hist, neg_hist


def ap_auroc_from_histograms(pos_hist: np.ndarray, neg_hist: np.ndarray) -> tuple[float, float]:
    """Compute exact AUROC and step-wise AP in [0, 1] from 1D positive and negative score histograms."""
    p_asc = np.asarray(pos_hist, dtype=np.float64)
    n_asc = np.asarray(neg_hist, dtype=np.float64)
    total_pos = float(p_asc.sum())
    total_neg = float(n_asc.sum())
    if total_pos <= 0.0 or total_neg <= 0.0:
        return float("nan"), float("nan")
    n_before = np.cumsum(n_asc) - n_asc
    auroc = float(np.sum(p_asc * (n_before + 0.5 * n_asc)) / (total_pos * total_neg))

    p_desc = p_asc[::-1]
    n_desc = n_asc[::-1]
    active = (p_desc + n_desc) > 0.0
    tp_cum = np.cumsum(p_desc[active])
    fp_cum = np.cumsum(n_desc[active])
    rec = tp_cum / total_pos
    prec = tp_cum / (tp_cum + fp_cum)
    prev_rec = np.empty_like(rec)
    prev_rec[0] = 0.0
    if rec.size > 1:
        prev_rec[1:] = rec[:-1]
    ap = float(np.sum((rec - prev_rec) * prec))
    return auroc, ap


def _bootstrap_ci_and_pvalue(boot_diffs: np.ndarray) -> tuple[float, float, float, float]:
    """Compute 95% percentile CI and Phipson-Smyth (k+1)/(B+1) two-sided Monte Carlo p-value."""
    ci_low = float(np.percentile(boot_diffs, 2.5))
    ci_high = float(np.percentile(boot_diffs, 97.5))
    valid_b = int(boot_diffs.size)
    neg_count = int(np.sum(boot_diffs <= 0.0))
    pos_count = int(np.sum(boot_diffs >= 0.0))
    k_min = min(neg_count, pos_count)
    raw_tail_fraction = float(k_min / valid_b)
    p_val = float(min(1.0, 2.0 * (k_min + 1.0) / (valid_b + 1.0)))
    return ci_low, ci_high, p_val, raw_tail_fraction


def paired_seed_image_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    labels: np.ndarray,
    *,
    class_names: Sequence[str] | None = None,
    metric_fn=None,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = PRIMARY_SEED,
) -> dict[str, float | int | str | None]:
    """Paired two-stage Seed x Image bootstrap for difference (scores_b - scores_a).

    When class_names spans multiple classes, computes stratified Per-Class Macro metric differences
    to prevent cross-class Simpson's Paradox. Returns status='SINGLE_CLASS_NA' on single-label sets.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    y = np.asarray(labels, dtype=np.uint8)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != y.shape[0]:
        raise ValueError(f"Expected [S, N] arrays matching labels [N], got {a.shape}, {b.shape}, {y.shape}")

    num_seeds, num_images = a.shape
    if metric_fn is None:
        metric_fn = lambda s, lab: average_precision_score(lab, s)

    cls_pools: list[tuple[np.ndarray, np.ndarray]] = []
    if class_names is not None and len(class_names) == num_images:
        cls_arr = np.asarray([str(c) for c in class_names])
        for cname in dict.fromkeys(cls_arr.tolist()):
            m_c = cls_arr == cname
            yc = y[m_c]
            pos_c = int(yc.sum())
            if 0 < pos_c < int(yc.size):
                idx_c = np.flatnonzero(m_c)
                cls_pools.append((idx_c[yc == 1], idx_c[yc == 0]))

    use_macro = len(cls_pools) > 1
    if not use_macro:
        positives = int(y.sum())
        if positives == 0 or positives == num_images:
            return {
                "mean_diff": None,
                "ci_low_95": None,
                "ci_high_95": None,
                "p_value": None,
                "raw_tail_fraction": None,
                "status": "SINGLE_CLASS_NA",
                "n_seeds": int(num_seeds),
                "n_images": int(num_images),
                "n_resamples": 0,
            }
        pos_pool = np.flatnonzero(y == 1)
        neg_pool = np.flatnonzero(y == 0)
        point_diffs = np.array([metric_fn(b[s], y) - metric_fn(a[s], y) for s in range(num_seeds)], dtype=np.float64)
    else:
        all_pools = [np.concatenate([p, n]) for p, n in cls_pools]
        point_diffs = np.array(
            [
                float(np.mean([metric_fn(b[s, idx_c], y[idx_c]) - metric_fn(a[s, idx_c], y[idx_c]) for idx_c in all_pools]))
                for s in range(num_seeds)
            ],
            dtype=np.float64,
        )
    observed_mean = float(point_diffs.mean())

    rng = np.random.default_rng(int(seed))
    boot_diffs = np.empty(n_resamples, dtype=np.float64)
    if not use_macro:
        for r in range(n_resamples):
            seed_idx = rng.integers(0, num_seeds, size=num_seeds)
            pos_draw = rng.choice(pos_pool, size=pos_pool.size, replace=True)
            neg_draw = rng.choice(neg_pool, size=neg_pool.size, replace=True)
            img_idx = np.concatenate([pos_draw, neg_draw])
            yb = y[img_idx]
            diffs_r = [metric_fn(b[s, img_idx], yb) - metric_fn(a[s, img_idx], yb) for s in seed_idx]
            boot_diffs[r] = float(np.mean(diffs_r))
    else:
        for r in range(n_resamples):
            seed_idx = rng.integers(0, num_seeds, size=num_seeds)
            cls_draws = [
                np.concatenate([
                    rng.choice(pos_c, size=pos_c.size, replace=True),
                    rng.choice(neg_c, size=neg_c.size, replace=True),
                ])
                for pos_c, neg_c in cls_pools
            ]
            diffs_r = [
                float(np.mean([metric_fn(b[s, idx_c], y[idx_c]) - metric_fn(a[s, idx_c], y[idx_c]) for idx_c in cls_draws]))
                for s in seed_idx
            ]
            boot_diffs[r] = float(np.mean(diffs_r))

    ci_low, ci_high, p_val, raw_tail = _bootstrap_ci_and_pvalue(boot_diffs)

    return {
        "mean_diff": observed_mean,
        "ci_low_95": ci_low,
        "ci_high_95": ci_high,
        "p_value": p_val,
        "raw_tail_fraction": raw_tail,
        "status": "OK",
        "macro_stratified": bool(use_macro),
        "n_seeds": int(num_seeds),
        "n_images": int(num_images),
        "n_resamples": int(n_resamples),
    }


def paired_seed_scalar_bootstrap(
    values_a: np.ndarray,
    values_b: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = PRIMARY_SEED,
) -> dict[str, float | int | str | None]:
    """Paired Seed x Image bootstrap on per-image continuous scores (e.g. per-image pixel AP/PRO)."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"Expected matching [S, N] arrays, got {a.shape} and {b.shape}")
    valid = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
    a_v = a[:, valid]
    b_v = b[:, valid]
    num_seeds, num_items = a_v.shape
    if num_items == 0:
        return {
            "mean_diff": None,
            "ci_low_95": None,
            "ci_high_95": None,
            "p_value": None,
            "raw_tail_fraction": None,
            "status": "NO_VALID_ITEMS",
            "n_seeds": int(num_seeds),
            "n_images": 0,
            "n_resamples": 0,
        }

    diff_mat = b_v - a_v  # [S, N_valid]
    observed_mean = float(diff_mat.mean())
    rng = np.random.default_rng(int(seed))
    boot_diffs = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        s_idx = rng.integers(0, num_seeds, size=num_seeds)
        i_idx = rng.integers(0, num_items, size=num_items)
        boot_diffs[r] = float(diff_mat[s_idx[:, None], i_idx[None, :]].mean())

    ci_low, ci_high, p_val, raw_tail = _bootstrap_ci_and_pvalue(boot_diffs)
    return {
        "mean_diff": observed_mean,
        "ci_low_95": ci_low,
        "ci_high_95": ci_high,
        "p_value": p_val,
        "raw_tail_fraction": raw_tail,
        "status": "OK",
        "n_seeds": int(num_seeds),
        "n_images": int(num_items),
        "n_resamples": int(n_resamples),
    }


def paired_seed_cluster_bootstrap(
    values_a: np.ndarray,
    values_b: np.ndarray,
    cluster_ids: Sequence[str],
    *,
    class_names: Sequence[str] | None = None,
    labels: np.ndarray | None = None,
    metric_fn=None,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = PRIMARY_SEED,
) -> dict[str, float | int | str | bool | None]:
    """Paired Seed x Cluster bootstrap keeping all slices/frames within each cluster_id intact."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != len(cluster_ids):
        raise ValueError("values_a, values_b [S, N] and cluster_ids [N] shapes must match")

    num_seeds, num_items = a.shape
    c_arr = np.asarray([str(c) for c in cluster_ids])
    unique_clusters = np.unique(c_arr)
    cluster_to_indices = [np.flatnonzero(c_arr == c) for c in unique_clusters]
    n_clusters = len(cluster_to_indices)

    rng = np.random.default_rng(int(seed))
    boot_diffs = np.empty(n_resamples, dtype=np.float64)

    if labels is not None and metric_fn is not None:
        y = np.asarray(labels, dtype=np.uint8)
        cls_groups: list[tuple[list[np.ndarray], list[int], list[int], np.ndarray]] = []
        if class_names is not None and len(class_names) == num_items:
            cls_arr = np.asarray([str(c) for c in class_names])
            for cname in dict.fromkeys(cls_arr.tolist()):
                m_c = cls_arr == cname
                yc = y[m_c]
                if 0 < int(yc.sum()) < int(yc.size):
                    sub_c_arr = c_arr[m_c]
                    orig_idx = np.flatnonzero(m_c)
                    c_idxs = [orig_idx[sub_c_arr == c] for c in np.unique(sub_c_arr)]
                    pos_cs = [ci for ci, idxs in enumerate(c_idxs) if y[idxs].any()]
                    neg_cs = [ci for ci, idxs in enumerate(c_idxs) if (~(y[idxs] > 0)).any()]
                    cls_groups.append((c_idxs, pos_cs, neg_cs, orig_idx))
        use_macro = len(cls_groups) > 1
        if not use_macro:
            if int(y.sum()) == 0 or int(y.sum()) == y.size:
                return {
                    "mean_diff": None,
                    "ci_low_95": None,
                    "ci_high_95": None,
                    "p_value": None,
                    "raw_tail_fraction": None,
                    "status": "SINGLE_CLASS_NA",
                    "n_seeds": int(num_seeds),
                    "n_images": int(num_items),
                    "n_clusters": int(n_clusters),
                    "small_cluster_warning": bool(n_clusters < 10),
                    "n_resamples": 0,
                }
            point_diffs = [metric_fn(b[s], y) - metric_fn(a[s], y) for s in range(num_seeds)]
            observed_mean = float(np.mean(point_diffs))
            pos_c = [ci for ci, idxs in enumerate(cluster_to_indices) if y[idxs].any()]
            neg_c = [ci for ci, idxs in enumerate(cluster_to_indices) if (~(y[idxs] > 0)).any()]
            for r in range(n_resamples):
                s_idx = rng.integers(0, num_seeds, size=num_seeds)
                for _ in range(100):
                    c_draw = rng.integers(0, n_clusters, size=n_clusters)
                    img_idx = np.concatenate([cluster_to_indices[c] for c in c_draw])
                    yb = y[img_idx]
                    if 0 < int(yb.sum()) < yb.size:
                        break
                else:
                    c_draw = np.array([rng.choice(pos_c), rng.choice(neg_c)] + rng.integers(0, n_clusters, size=max(0, n_clusters - 2)).tolist())
                    img_idx = np.concatenate([cluster_to_indices[c] for c in c_draw])
                    yb = y[img_idx]
                boot_diffs[r] = float(np.mean([metric_fn(b[s, img_idx], yb) - metric_fn(a[s, img_idx], yb) for s in s_idx]))
        else:
            point_diffs = [
                float(np.mean([metric_fn(b[s, orig], y[orig]) - metric_fn(a[s, orig], y[orig]) for _, _, _, orig in cls_groups]))
                for s in range(num_seeds)
            ]
            observed_mean = float(np.mean(point_diffs))
            for r in range(n_resamples):
                s_idx = rng.integers(0, num_seeds, size=num_seeds)
                drawn_per_cls: list[np.ndarray] = []
                for c_idxs, pos_cs, neg_cs, _ in cls_groups:
                    n_cc = len(c_idxs)
                    for _ in range(50):
                        c_draw = rng.integers(0, n_cc, size=n_cc)
                        idx_c = np.concatenate([c_idxs[c] for c in c_draw])
                        yc = y[idx_c]
                        if 0 < int(yc.sum()) < yc.size:
                            break
                    else:
                        c_draw = np.array([rng.choice(pos_cs), rng.choice(neg_cs)] + rng.integers(0, n_cc, size=max(0, n_cc - 2)).tolist())
                        idx_c = np.concatenate([c_idxs[c] for c in c_draw])
                    drawn_per_cls.append(idx_c)
                boot_diffs[r] = float(np.mean([
                    float(np.mean([metric_fn(b[s, idx_c], y[idx_c]) - metric_fn(a[s, idx_c], y[idx_c]) for idx_c in drawn_per_cls]))
                    for s in s_idx
                ]))
    else:
        valid = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
        if not valid.any():
            return {
                "mean_diff": None,
                "ci_low_95": None,
                "ci_high_95": None,
                "p_value": None,
                "raw_tail_fraction": None,
                "status": "NO_VALID_ITEMS",
                "n_seeds": int(num_seeds),
                "n_images": 0,
                "n_clusters": 0,
                "small_cluster_warning": True,
                "n_resamples": 0,
            }
        diff_mat = b - a
        valid_clusters = [idxs[valid[idxs]] for idxs in cluster_to_indices if valid[idxs].any()]
        n_vc = len(valid_clusters)
        observed_mean = float(diff_mat[:, valid].mean())
        for r in range(n_resamples):
            s_idx = rng.integers(0, num_seeds, size=num_seeds)
            c_draw = rng.integers(0, n_vc, size=n_vc)
            img_idx = np.concatenate([valid_clusters[c] for c in c_draw])
            boot_diffs[r] = float(diff_mat[s_idx[:, None], img_idx[None, :]].mean())
        n_clusters = n_vc

    ci_low, ci_high, p_val, raw_tail = _bootstrap_ci_and_pvalue(boot_diffs)
    return {
        "mean_diff": observed_mean,
        "ci_low_95": ci_low,
        "ci_high_95": ci_high,
        "p_value": p_val,
        "raw_tail_fraction": raw_tail,
        "status": "OK",
        "n_seeds": int(num_seeds),
        "n_images": int(num_items),
        "n_clusters": int(n_clusters),
        "small_cluster_warning": bool(n_clusters < 10),
        "n_resamples": int(n_resamples),
    }


def paired_seed_dataset_pixel_ap_bootstrap(
    pos_hist_a: np.ndarray,
    neg_hist_a: np.ndarray,
    pos_hist_b: np.ndarray,
    neg_hist_b: np.ndarray,
    *,
    class_names: Sequence[str] | None = None,
    cluster_ids: Sequence[str] | None = None,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = PRIMARY_SEED,
) -> dict[str, float | int | str | bool | None]:
    """Exact-binned paired Seed x Image/Cluster bootstrap for Dataset-Level Pixel AP (including normal images)."""
    pa = np.asarray(pos_hist_a, dtype=np.float64)
    na = np.asarray(neg_hist_a, dtype=np.float64)
    pb = np.asarray(pos_hist_b, dtype=np.float64)
    nb = np.asarray(neg_hist_b, dtype=np.float64)
    if pa.shape != na.shape or pa.shape != pb.shape or pa.shape != nb.shape or pa.ndim != 3:
        raise ValueError(f"Expected matching [S, N, B] pixel histogram arrays, got {pa.shape}")

    num_seeds, num_items, n_bins = pa.shape
    has_pos = pa[0].sum(axis=1) > 0
    has_neg = na[0].sum(axis=1) > 0

    # Group by class_names when multi-class, else single cohort group
    cls_arr = np.asarray([str(c) for c in class_names]) if class_names is not None and len(class_names) == num_items else np.full(num_items, "_all")
    c_arr = np.asarray([str(c) for c in cluster_ids]) if cluster_ids is not None and len(cluster_ids) == num_items else None

    cls_groups: list[tuple[np.ndarray, list[np.ndarray] | None]] = []
    unique_cls = list(dict.fromkeys(cls_arr.tolist()))
    for cname in unique_cls:
        idx_c = np.flatnonzero(cls_arr == cname)
        if int(pa[0, idx_c].sum()) <= 0 or int(na[0, idx_c].sum()) <= 0:
            continue
        if c_arr is not None:
            sub_c = c_arr[idx_c]
            cl_list = [idx_c[sub_c == c] for c in np.unique(sub_c)]
            cls_groups.append((idx_c, cl_list))
        else:
            cls_groups.append((idx_c, None))

    if not cls_groups:
        return {
            "mean_diff": None,
            "ci_low_95": None,
            "ci_high_95": None,
            "p_value": None,
            "raw_tail_fraction": None,
            "status": "NO_VALID_ITEMS",
            "n_seeds": int(num_seeds),
            "n_images": int(num_items),
            "n_clusters": int(len(np.unique(c_arr))) if c_arr is not None else int(num_items),
            "small_cluster_warning": bool(c_arr is not None and len(np.unique(c_arr)) < 10),
            "n_resamples": 0,
        }

    def _macro_ap_from_weights(seed_idx: int, weights_list: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float]:
        ap_a_vals = []
        ap_b_vals = []
        for idx_c, w_c in weights_list:
            pa_sum = w_c @ pa[seed_idx, idx_c]
            na_sum = w_c @ na[seed_idx, idx_c]
            pb_sum = w_c @ pb[seed_idx, idx_c]
            nb_sum = w_c @ nb[seed_idx, idx_c]
            _, ap_a = ap_auroc_from_histograms(pa_sum, na_sum)
            _, ap_b = ap_auroc_from_histograms(pb_sum, nb_sum)
            if math.isfinite(ap_a) and math.isfinite(ap_b):
                ap_a_vals.append(ap_a * 100.0)
                ap_b_vals.append(ap_b * 100.0)
        if not ap_a_vals:
            return float("nan"), float("nan")
        return float(np.mean(ap_a_vals)), float(np.mean(ap_b_vals))

    ones_weights = [(idx_c, np.ones(idx_c.size, dtype=np.float64)) for idx_c, _ in cls_groups]
    obs_diffs = []
    for s in range(num_seeds):
        ap_a_s, ap_b_s = _macro_ap_from_weights(s, ones_weights)
        obs_diffs.append(ap_b_s - ap_a_s)
    observed_mean = float(np.mean(obs_diffs))

    # Precompute pools for stratified O(1) weighted histogram resampling
    prepared = []
    total_clusters = 0
    for idx_c, cl_list in cls_groups:
        n_c = idx_c.size
        if cl_list is not None:
            total_clusters += len(cl_list)
            cl_local = [np.searchsorted(idx_c, gi) for gi in cl_list]
            pos_cl = [ci for ci, li in enumerate(cl_local) if bool(has_pos[idx_c[li]].any())]
            neg_cl = [ci for ci, li in enumerate(cl_local) if bool(has_neg[idx_c[li]].any())]
            prepared.append(("cluster", idx_c, cl_local, pos_cl, neg_cl))
        else:
            pos_loc = np.flatnonzero(has_pos[idx_c])
            neg_loc = np.flatnonzero(~has_pos[idx_c])
            prepared.append(("image", idx_c, n_c, pos_loc, neg_loc))

    rng = np.random.default_rng(int(seed))
    boot_diffs = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        s_idx = rng.integers(0, num_seeds, size=num_seeds)
        w_list: list[tuple[np.ndarray, np.ndarray]] = []
        for mode_g, idx_c, aux_a, pos_pool_g, neg_pool_g in prepared:
            n_c = idx_c.size
            if mode_g == "image":
                if pos_pool_g.size > 0 and neg_pool_g.size > 0:
                    dp = rng.choice(pos_pool_g, size=pos_pool_g.size, replace=True)
                    dn = rng.choice(neg_pool_g, size=neg_pool_g.size, replace=True)
                    loc_draw = np.concatenate([dp, dn])
                else:
                    loc_draw = rng.integers(0, n_c, size=n_c)
                w_c = np.bincount(loc_draw, minlength=n_c).astype(np.float64)
            else:
                cl_local = aux_a
                n_cl = len(cl_local)
                w_c = np.zeros(n_c, dtype=np.float64)
                for _ in range(30):
                    cd = rng.integers(0, n_cl, size=n_cl)
                    loc_draw = np.concatenate([cl_local[c] for c in cd])
                    if bool(has_pos[idx_c[loc_draw]].any()) and bool(has_neg[idx_c[loc_draw]].any()):
                        w_c = np.bincount(loc_draw, minlength=n_c).astype(np.float64)
                        break
                else:
                    forced = [rng.choice(pos_pool_g), rng.choice(neg_pool_g)] + rng.integers(0, n_cl, size=max(0, n_cl - 2)).tolist()
                    loc_draw = np.concatenate([cl_local[c] for c in forced])
                    w_c = np.bincount(loc_draw, minlength=n_c).astype(np.float64)
            w_list.append((idx_c, w_c))
        diffs_r = []
        for s in s_idx:
            ap_a_s, ap_b_s = _macro_ap_from_weights(int(s), w_list)
            diffs_r.append(ap_b_s - ap_a_s)
        boot_diffs[r] = float(np.mean(diffs_r))

    ci_low, ci_high, p_val, raw_tail = _bootstrap_ci_and_pvalue(boot_diffs)
    n_cl_out = int(total_clusters) if c_arr is not None else int(num_items)
    return {
        "mean_diff": observed_mean,
        "ci_low_95": ci_low,
        "ci_high_95": ci_high,
        "p_value": p_val,
        "raw_tail_fraction": raw_tail,
        "status": "OK",
        "n_seeds": int(num_seeds),
        "n_images": int(num_items),
        "n_clusters": n_cl_out,
        "small_cluster_warning": bool(c_arr is not None and n_cl_out < 10),
        "n_resamples": int(n_resamples),
    }


def holm_bonferroni_adjust(p_values: Iterable[float]) -> list[float]:
    """Adjust p-values using Holm-Bonferroni step-down procedure."""
    p_arr = np.asarray(list(p_values), dtype=np.float64)
    m = len(p_arr)
    if m == 0:
        return []
    order = np.argsort(p_arr)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_arr[idx]) * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return [float(x) for x in adjusted]
