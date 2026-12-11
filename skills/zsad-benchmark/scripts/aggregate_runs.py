"""Aggregate runs.jsonl + per-image predictions with Paired Seed x Image/Cluster Bootstrap & Holm-Bonferroni."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

NEXTGEN_ROOT = Path(__file__).resolve().parents[3]
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))

from src.config import BOOTSTRAP_RESAMPLES, PARAM_REDUCTION_MIN_X, PRE_REGISTERED_ABLATION_ARMS, PRIMARY_SEED, SEEDS
from src.metrics import (
    holm_bonferroni_adjust,
    paired_seed_cluster_bootstrap,
    paired_seed_dataset_pixel_ap_bootstrap,
    paired_seed_image_bootstrap,
    paired_seed_scalar_bootstrap,
)

VALID_COHORTS = ("all", "image_excluded", "cluster_excluded")
KNOWN_BASELINE_MODELS = frozenset({"E09_1View", "E09_4TTA", "A15_1View", "A15_4TTA"})


def summarize_runs(runs_path: Path) -> list[dict]:
    if not runs_path.exists():
        return []
    rows = []
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _index_unique_seed_records(records: list[dict], role: str) -> dict[int, dict]:
    by_seed: dict[int, dict] = {}
    for rec in records:
        key_fields = ("model_name", "target_dataset", "source_dataset", "score_rule", "seed")
        if any(rec.get(k) is None for k in key_fields):
            raise ValueError(f"{role} record missing required scientific identity fields {key_fields}: {rec}")
        if rec.get("evaluator_mode") != "benchmark_exact":
            raise ValueError(
                f"{role} record must use evaluator_mode='benchmark_exact', got {rec.get('evaluator_mode')!r}"
            )
        seed = int(rec["seed"])
        if seed in by_seed:
            raise ValueError(
                f"Duplicate {role} record for ({rec['model_name']}, {rec['target_dataset']}, {rec['source_dataset']}, {rec['score_rule']}, seed={seed})"
            )
        by_seed[seed] = rec
    return by_seed


def _validate_recipe_match(base_recs: list[dict], cand_recs: list[dict]) -> None:
    base_recipes = {(str(r.get("source_dataset")), str(r.get("target_dataset")), str(r.get("score_rule"))) for r in base_recs}
    cand_recipes = {(str(r.get("source_dataset")), str(r.get("target_dataset")), str(r.get("score_rule"))) for r in cand_recs}
    if len(base_recipes) != 1:
        raise ValueError(f"Baseline records mix recipes: {base_recipes}")
    if len(cand_recipes) != 1:
        raise ValueError(f"Candidate records mix recipes: {cand_recipes}")
    if base_recipes != cand_recipes:
        raise ValueError(f"Baseline recipe {base_recipes} != candidate recipe {cand_recipes}")


def _load_aligned_predictions(
    base_records: list[dict],
    cand_records: list[dict],
    *,
    cohort: str = "all",
    allow_fixed_baseline: bool = True,
):
    if cohort not in VALID_COHORTS:
        raise ValueError(f"Invalid cohort {cohort!r}; expected one of {VALID_COHORTS}")

    base_by_seed = _index_unique_seed_records(base_records, "baseline")
    cand_by_seed = _index_unique_seed_records(cand_records, "candidate")
    _validate_recipe_match(list(base_by_seed.values()), list(cand_by_seed.values()))

    is_fixed_baseline = bool(allow_fixed_baseline and len(base_by_seed) == 1 and len(cand_by_seed) > 1)
    if is_fixed_baseline:
        only_base = next(iter(base_by_seed.values()))
        common_seeds = sorted(cand_by_seed)
        seed_pairs = [(only_base, cand_by_seed[s], s) for s in common_seeds]
    else:
        common_seeds = sorted(set(base_by_seed) & set(cand_by_seed))
        if not common_seeds:
            raise ValueError("No overlapping seeds between baseline and candidate records")
        seed_pairs = [(base_by_seed[s], cand_by_seed[s], s) for s in common_seeds]

    ref_rec = seed_pairs[0][0]
    exp_source = str(ref_rec["source_dataset"])
    exp_rule = str(ref_rec["score_rule"])
    with np.load(ref_rec["predictions_path"], allow_pickle=False) as ref:
        ref_ids = [str(x) for x in ref["image_ids"].tolist()]
        if len(ref_ids) != len(set(ref_ids)):
            raise ValueError("Duplicate image_ids detected in baseline predictions")
        labels = ref["labels"].astype(np.uint8)
        clusters = [str(x) for x in ref["cluster_ids"].tolist()]
        classes = [str(x) for x in ref["class_names"].tolist()] if "class_names" in ref.files else None
        ref_img_expl = ref["is_exploratory"].astype(bool) if "is_exploratory" in ref.files else None
        ref_clust_expl = (
            ref["is_cluster_or_neardup_exploratory"].astype(bool)
            if "is_cluster_or_neardup_exploratory" in ref.files
            else None
        )

    scores_a, scores_b = [], []
    px_a, px_b = [], []
    ph_a_list, nh_a_list, ph_b_list, nh_b_list = [], [], [], []
    all_have_hists = True
    for rec_a, rec_b, s in seed_pairs:
        with np.load(rec_a["predictions_path"], allow_pickle=False) as da, np.load(rec_b["predictions_path"], allow_pickle=False) as db:
            for tag, d_npz in (("baseline", da), ("candidate", db)):
                if "source_dataset" in d_npz.files and str(d_npz["source_dataset"].item()) != exp_source:
                    raise ValueError(f"{tag} seed={s} artifact source_dataset mismatch vs record {exp_source!r}")
                if "score_rule" in d_npz.files and str(d_npz["score_rule"].item()) != exp_rule:
                    raise ValueError(f"{tag} seed={s} artifact score_rule mismatch vs record {exp_rule!r}")

            ids_a = [str(x) for x in da["image_ids"].tolist()]
            ids_b = [str(x) for x in db["image_ids"].tolist()]
            if len(ids_a) != len(set(ids_a)):
                raise ValueError(f"Duplicate image_ids detected in baseline artifact seed={s}")
            if len(ids_b) != len(set(ids_b)):
                raise ValueError(f"Duplicate image_ids detected in candidate artifact seed={s}")

            map_a = {iid: idx for idx, iid in enumerate(ids_a)}
            map_b = {iid: idx for idx, iid in enumerate(ids_b)}
            if set(map_a) != set(ref_ids) or set(map_b) != set(ref_ids):
                raise ValueError(f"Mismatched image_id sets for seed={s}")

            ord_a = list(range(len(ref_ids))) if ids_a == ref_ids else [map_a[iid] for iid in ref_ids]
            ord_b = list(range(len(ref_ids))) if ids_b == ref_ids else [map_b[iid] for iid in ref_ids]

            if not np.array_equal(da["labels"].astype(np.uint8)[ord_a], labels):
                raise ValueError(f"Baseline labels mismatch ref on seed={s}")
            if not np.array_equal(db["labels"].astype(np.uint8)[ord_b], labels):
                raise ValueError(f"Candidate labels mismatch baseline on seed={s}")
            cand_clusters = [str(db["cluster_ids"][i]) for i in ord_b]
            base_clusters = [str(da["cluster_ids"][i]) for i in ord_a]
            if base_clusters != clusters:
                raise ValueError(
                    f"Baseline cluster_ids mismatch ref on seed={s}: "
                    f"sample base={base_clusters[:3]} vs ref={clusters[:3]} "
                    f"(baseline_sha={rec_a.get('nextgen_src_sha256')})"
                )
            if cand_clusters != clusters:
                raise ValueError(
                    f"Candidate cluster_ids mismatch baseline on seed={s}: "
                    f"sample cand={cand_clusters[:3]} (sha={rec_b.get('nextgen_src_sha256')}) "
                    f"vs baseline={clusters[:3]} (sha={rec_a.get('nextgen_src_sha256')}). "
                    "Re-run baseline_eval if baseline .npz uses legacy stem-only cluster_ids."
                )

            if ref_img_expl is not None:
                if "is_exploratory" in da.files and not np.array_equal(da["is_exploratory"].astype(bool)[ord_a], ref_img_expl):
                    raise ValueError(f"Baseline is_exploratory mismatch on seed={s}")
                if "is_exploratory" in db.files and not np.array_equal(db["is_exploratory"].astype(bool)[ord_b], ref_img_expl):
                    raise ValueError(f"Candidate is_exploratory mismatch on seed={s}")
            elif "is_exploratory" in db.files and cohort != "all":
                raise ValueError(f"Baseline artifact missing is_exploratory flag required for cohort={cohort!r}")

            if ref_clust_expl is not None:
                if "is_cluster_or_neardup_exploratory" in da.files and not np.array_equal(da["is_cluster_or_neardup_exploratory"].astype(bool)[ord_a], ref_clust_expl):
                    raise ValueError(f"Baseline is_cluster_or_neardup_exploratory mismatch on seed={s}")
                if "is_cluster_or_neardup_exploratory" in db.files and not np.array_equal(db["is_cluster_or_neardup_exploratory"].astype(bool)[ord_b], ref_clust_expl):
                    raise ValueError(f"Candidate is_cluster_or_neardup_exploratory mismatch on seed={s}")

            scores_a.append(da["image_scores"][ord_a])
            scores_b.append(db["image_scores"][ord_b])
            px_a.append(da["per_image_pixel_ap"][ord_a])
            px_b.append(db["per_image_pixel_ap"][ord_b])
            if (
                "pixel_pos_hist" in da.files
                and "pixel_neg_hist" in da.files
                and "pixel_pos_hist" in db.files
                and "pixel_neg_hist" in db.files
            ):
                ph_a_list.append(da["pixel_pos_hist"][ord_a])
                nh_a_list.append(da["pixel_neg_hist"][ord_a])
                ph_b_list.append(db["pixel_pos_hist"][ord_b])
                nh_b_list.append(db["pixel_neg_hist"][ord_b])
            else:
                all_have_hists = False

    sa = np.stack(scores_a, axis=0)
    sb = np.stack(scores_b, axis=0)
    pa = np.stack(px_a, axis=0)
    pb = np.stack(px_b, axis=0)

    if cohort == "image_excluded":
        if ref_img_expl is None:
            raise ValueError("Cannot filter cohort='image_excluded': artifact lacks is_exploratory")
        keep = ~ref_img_expl
    elif cohort == "cluster_excluded":
        if ref_clust_expl is None:
            raise ValueError("Cannot filter cohort='cluster_excluded': artifact lacks is_cluster_or_neardup_exploratory")
        keep = ~ref_clust_expl
    else:
        keep = np.ones(labels.shape[0], dtype=bool)

    if not keep.any():
        raise ValueError(f"No samples retained after applying cohort={cohort!r} filter")

    sa = sa[:, keep]
    sb = sb[:, keep]
    pa = pa[:, keep]
    pb = pb[:, keep]
    labels = labels[keep]
    clusters = [c for c, k in zip(clusters, keep.tolist()) if k]
    classes_f = None if classes is None else [c for c, k in zip(classes, keep.tolist()) if k]
    if all_have_hists and ph_a_list:
        ph_a = np.stack(ph_a_list, axis=0)[:, keep, :]
        nh_a = np.stack(nh_a_list, axis=0)[:, keep, :]
        ph_b = np.stack(ph_b_list, axis=0)[:, keep, :]
        nh_b = np.stack(nh_b_list, axis=0)[:, keep, :]
    else:
        ph_a = nh_a = ph_b = nh_b = None
    return sa, sb, pa, pb, labels, clusters, classes_f, ph_a, nh_a, ph_b, nh_b, common_seeds


def _find_cuda_gate_pass(records: list[dict], candidate_model: str, cand_records: list[dict]) -> bool:
    cand_shas = {
        str(r.get("nextgen_src_sha256"))
        for r in cand_records
        if r.get("nextgen_src_sha256")
    }
    for r in records:
        if r.get("status") != "COMPLETED":
            continue
        if r.get("scope") not in ("CUDA_THROUGHPUT_GATE", "CUDA_GATE"):
            continue
        if r.get("model_name") not in (candidate_model, "SparseSub-ProtoCoPS-ACD-CLIP"):
            continue
        if cand_shas and r.get("nextgen_src_sha256") and str(r.get("nextgen_src_sha256")) not in cand_shas:
            continue
        m = r.get("metrics") or {}
        if not str(m.get("device", "")).startswith("cuda"):
            continue
        if m.get("gate_pass") is not True:
            continue
        if float(m.get("param_reduction_x", 0.0)) < float(PARAM_REDUCTION_MIN_X):
            continue
        batches = m.get("batches", {})
        b4_speeds = [
            float(v.get("speedup_vs_1view", 0.0))
            for bs_str, v in batches.items()
            if str(bs_str).isdigit() and int(bs_str) >= 4
        ]
        if b4_speeds and min(b4_speeds) >= 1.5:
            return True
        if not batches and float(m.get("speedup_vs_a15_1view", 0.0)) >= 1.5 and max([int(b) for b in m.get("batch_sizes", [])] or [0]) >= 4:
            return True
    return False


def decide_frozen_plan_verdict(
    ci_low: float | None,
    ci_high: float | None,
    p_holm: float | None,
    *,
    efficiency_pass: bool | None = None,
    sufficient_seeds: bool = True,
) -> str:
    if ci_low is None or ci_high is None or p_holm is None or not sufficient_seeds:
        return "Inconclusive"
    if ci_high < 0.0:
        return "Rejected"
    if ci_low > 0.0 and p_holm < 0.05 and efficiency_pass is True:
        return "Supported"
    return "Inconclusive"


def _dataset_point_summary(base_recs: list[dict], cand_recs: list[dict], cohort: str) -> dict[str, float | None]:
    def _extract(rec: dict, key: str) -> float | None:
        m = rec.get("metrics") or {}
        if cohort == "image_excluded":
            sub = m.get("image_exclusion_sensitivity") or {}
            v = sub.get(key)
        elif cohort == "cluster_excluded":
            sub = m.get("cluster_disjoint_holdout") or m.get("confirmatory_holdout") or {}
            v = sub.get(key)
        else:
            v = m.get(key)
        return None if v is None else float(v)

    b_ap = [x for r in base_recs if (x := _extract(r, "pixel_ap")) is not None]
    c_ap = [x for r in cand_recs if (x := _extract(r, "pixel_ap")) is not None]
    b_auc = [x for r in base_recs if (x := _extract(r, "pixel_auroc")) is not None]
    c_auc = [x for r in cand_recs if (x := _extract(r, "pixel_auroc")) is not None]
    return {
        "dataset_pixel_ap_diff": None if not (b_ap and c_ap) else float(np.mean(c_ap) - np.mean(b_ap)),
        "dataset_pixel_auroc_diff": None if not (b_auc and c_auc) else float(np.mean(c_auc) - np.mean(b_auc)),
    }


def compare_arms(
    records: list[dict],
    *,
    baseline_model: str,
    target_dataset: str,
    source_dataset: str | None = None,
    score_rule: str | None = None,
    candidate_models: list[str] | tuple[str, ...] | None = None,
    allow_fixed_baseline: bool = True,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = PRIMARY_SEED,
    efficiency_pass: bool | None = None,
    required_seeds: tuple[int, ...] | None = SEEDS,
    pre_registered_family_size: int = len(PRE_REGISTERED_ABLATION_ARMS),
    cohort: str = "all",
) -> list[dict]:
    completed = [
        r for r in records
        if r.get("status", "COMPLETED") == "COMPLETED"
        and r.get("target_dataset") == target_dataset
        and (source_dataset is None or r.get("source_dataset") == source_dataset)
        and (score_rule is None or r.get("score_rule") == score_rule)
        and r.get("predictions_path")
    ]
    base_recs = [r for r in completed if r.get("model_name") == baseline_model]
    if not base_recs:
        raise ValueError(f"No completed predictions found for baseline {baseline_model!r} on {target_dataset!r}")

    if candidate_models is not None:
        allowed_cands = set(candidate_models) - {baseline_model}
        cand_models = sorted({r["model_name"] for r in completed if r["model_name"] in allowed_cands})
    else:
        excluded_baselines = KNOWN_BASELINE_MODELS | {baseline_model}
        cand_models = sorted({r["model_name"] for r in completed if r["model_name"] not in excluded_baselines})
    comparisons: list[dict] = []
    pvals_img: list[float] = []
    pvals_px: list[float] = []
    pvals_px_cluster: list[float] = []

    req_sorted = None if required_seeds is None else tuple(sorted(int(s) for s in required_seeds))

    for model_name in cand_models:
        c_recs = [r for r in completed if r.get("model_name") == model_name]
        sa, sb, pa, pb, labels, clusters, classes_f, ph_a, nh_a, ph_b, nh_b, common_seeds = _load_aligned_predictions(
            base_recs,
            c_recs,
            cohort=cohort,
            allow_fixed_baseline=allow_fixed_baseline,
        )
        baseline_fixed = bool(
            allow_fixed_baseline
            and len({int(r["seed"]) for r in base_recs}) == 1
            and len({int(r["seed"]) for r in c_recs}) > 1
        )
        sufficient_seeds = (
            (tuple(common_seeds) == req_sorted)
            if req_sorted is not None
            else (len(common_seeds) >= len(SEEDS))
        )

        img_ap_boot = paired_seed_image_bootstrap(
            sa, sb, labels, class_names=classes_f, metric_fn=lambda s, y: average_precision_score(y, s) * 100.0, n_resamples=n_resamples, seed=seed
        )
        img_auc_boot = paired_seed_image_bootstrap(
            sa, sb, labels, class_names=classes_f, metric_fn=lambda s, y: roc_auc_score(y, s) * 100.0, n_resamples=n_resamples, seed=seed
        )
        px_ap_img_boot = paired_seed_scalar_bootstrap(pa, pb, n_resamples=n_resamples, seed=seed)
        px_ap_cluster_boot = paired_seed_cluster_bootstrap(pa, pb, clusters, n_resamples=n_resamples, seed=seed)
        img_ap_cluster_boot = paired_seed_cluster_bootstrap(
            sa, sb, clusters, class_names=classes_f, labels=labels, metric_fn=lambda s, y: average_precision_score(y, s) * 100.0, n_resamples=n_resamples, seed=seed
        )

        ds_px_ap_boot = None
        ds_px_ap_cluster_boot = None
        if ph_a is not None and nh_a is not None and ph_b is not None and nh_b is not None:
            ds_px_ap_boot = paired_seed_dataset_pixel_ap_bootstrap(
                ph_a, nh_a, ph_b, nh_b, class_names=classes_f, cluster_ids=None, n_resamples=n_resamples, seed=seed
            )
            ds_px_ap_cluster_boot = paired_seed_dataset_pixel_ap_bootstrap(
                ph_a, nh_a, ph_b, nh_b, class_names=classes_f, cluster_ids=clusters, n_resamples=n_resamples, seed=seed
            )

        primary_px_boot = ds_px_ap_boot if (ds_px_ap_boot is not None and ds_px_ap_boot["status"] == "OK") else px_ap_img_boot
        primary_px_cluster_boot = ds_px_ap_cluster_boot if (ds_px_ap_cluster_boot is not None and ds_px_ap_cluster_boot["status"] == "OK") else px_ap_cluster_boot

        pvals_img.append(1.0 if img_ap_boot["p_value"] is None else float(img_ap_boot["p_value"]))
        pvals_px.append(1.0 if primary_px_boot["p_value"] is None else float(primary_px_boot["p_value"]))
        pvals_px_cluster.append(1.0 if primary_px_cluster_boot["p_value"] is None else float(primary_px_cluster_boot["p_value"]))
        eff_ok = bool(efficiency_pass) if efficiency_pass is not None else _find_cuda_gate_pass(records, model_name, c_recs)
        comparisons.append({
            "baseline": baseline_model,
            "baseline_fixed_checkpoint": baseline_fixed,
            "candidate": model_name,
            "source_dataset": str(c_recs[0].get("source_dataset")),
            "target_dataset": target_dataset,
            "score_rule": str(c_recs[0].get("score_rule")),
            "cohort": cohort,
            "common_seeds": common_seeds,
            "sufficient_seeds": sufficient_seeds,
            "status": "OK" if sufficient_seeds else "INSUFFICIENT_SEEDS",
            "efficiency_pass": eff_ok,
            **_dataset_point_summary(base_recs, c_recs, cohort),
            "image_ap_boot": img_ap_boot,
            "image_auc_boot": img_auc_boot,
            "per_image_pixel_ap_boot": px_ap_img_boot,
            "per_image_pixel_ap_cluster_boot": px_ap_cluster_boot,
            "dataset_pixel_ap_boot": ds_px_ap_boot,
            "dataset_pixel_ap_cluster_boot": ds_px_ap_cluster_boot,
            "primary_pixel_ap_boot": primary_px_boot,
            "primary_pixel_ap_cluster_boot": primary_px_cluster_boot,
            "image_ap_cluster_boot": img_ap_cluster_boot,
        })

    if comparisons:
        n_comp = len(comparisons)
        pad_len = max(0, int(pre_registered_family_size) - n_comp)
        adj_img = holm_bonferroni_adjust(pvals_img + [1.0] * pad_len)[:n_comp]
        adj_px = holm_bonferroni_adjust(pvals_px + [1.0] * pad_len)[:n_comp]
        adj_px_cluster = holm_bonferroni_adjust(pvals_px_cluster + [1.0] * pad_len)[:n_comp]
    else:
        adj_img = []
        adj_px = []
        adj_px_cluster = []

    for row, hi, hp, hpc in zip(comparisons, adj_img, adj_px, adj_px_cluster):
        row["holm_p_image_ap"] = hi
        row["holm_p_pixel_ap"] = hp
        row["holm_p_cluster_pixel_ap"] = hpc
        px_boot = row["primary_pixel_ap_boot"]
        pxc_boot = row["primary_pixel_ap_cluster_boot"]
        img_boot = row["image_ap_boot"]

        v_px = decide_frozen_plan_verdict(
            px_boot["ci_low_95"],
            px_boot["ci_high_95"],
            hp,
            efficiency_pass=row["efficiency_pass"],
            sufficient_seeds=row["sufficient_seeds"],
        )
        ds_px_diff = row.get("dataset_pixel_ap_diff")
        if ds_px_diff is not None and float(ds_px_diff) <= 0.0 and v_px == "Supported":
            v_px = "Inconclusive"
        if pxc_boot["status"] != "OK":
            v_px_cluster = "N/A"
        elif int(pxc_boot.get("n_clusters", 0)) < 10:
            v_px_cluster = "SMALL_CLUSTER_NA"
        else:
            v_px_cluster = decide_frozen_plan_verdict(
                pxc_boot["ci_low_95"],
                pxc_boot["ci_high_95"],
                hpc,
                efficiency_pass=row["efficiency_pass"],
                sufficient_seeds=row["sufficient_seeds"],
            )
        v_img = (
            decide_frozen_plan_verdict(
                img_boot["ci_low_95"],
                img_boot["ci_high_95"],
                hi,
                efficiency_pass=row["efficiency_pass"],
                sufficient_seeds=row["sufficient_seeds"],
            )
            if img_boot["status"] == "OK"
            else "N/A"
        )
        row["verdict_pixel_ap"] = v_px
        row["verdict_cluster_pixel_ap"] = v_px_cluster
        row["verdict_image_ap"] = v_img
        if img_boot["status"] != "OK":
            row["verdict"] = v_px
        elif "Rejected" in (v_px, v_img):
            row["verdict"] = "Rejected"
        elif v_px == "Supported" and v_img == "Supported":
            row["verdict"] = "Supported"
        else:
            row["verdict"] = "Inconclusive"
    return comparisons


def compare_composite_targets(
    records: list[dict],
    *,
    baseline_model: str,
    target_datasets: list[str] | tuple[str, ...],
    source_dataset: str | None = None,
    score_rule: str | None = None,
    candidate_models: list[str] | tuple[str, ...] | None = None,
    allow_fixed_baseline: bool = True,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = PRIMARY_SEED,
    required_seeds: tuple[int, ...] | None = SEEDS,
    cohort: str = "all",
) -> list[dict]:
    """Aggregate equal-weight composite endpoint across multiple datasets (e.g. Medical-6 Mean)."""
    per_ds_rows: dict[str, dict[str, dict]] = {}
    for tgt in target_datasets:
        ds_comps = compare_arms(
            records,
            baseline_model=baseline_model,
            target_dataset=tgt,
            source_dataset=source_dataset,
            score_rule=score_rule,
            candidate_models=candidate_models,
            allow_fixed_baseline=allow_fixed_baseline,
            n_resamples=n_resamples,
            seed=seed,
            required_seeds=required_seeds,
            cohort=cohort,
        )
        for r in ds_comps:
            per_ds_rows.setdefault(r["candidate"], {})[tgt] = r

    composite: list[dict] = []
    for cand, by_tgt in sorted(per_ds_rows.items()):
        rows = [by_tgt[t] for t in target_datasets if t in by_tgt]
        px_diffs = [float(r["dataset_pixel_ap_diff"]) for r in rows if r.get("dataset_pixel_ap_diff") is not None]
        auc_diffs = [float(r["dataset_pixel_auroc_diff"]) for r in rows if r.get("dataset_pixel_auroc_diff") is not None]
        img_diffs = [float(r["image_ap_boot"]["mean_diff"]) for r in rows if r["image_ap_boot"].get("mean_diff") is not None]
        all_supported = len(rows) == len(target_datasets) and all(r["verdict_pixel_ap"] == "Supported" for r in rows)
        any_rejected = any(r["verdict"] == "Rejected" for r in rows)
        composite.append({
            "baseline": baseline_model,
            "candidate": cand,
            "targets": list(target_datasets),
            "n_targets_present": len(rows),
            "cohort": cohort,
            "mean_dataset_pixel_ap_diff": None if not px_diffs else float(np.mean(px_diffs)),
            "mean_dataset_pixel_auroc_diff": None if not auc_diffs else float(np.mean(auc_diffs)),
            "mean_image_ap_diff": None if not img_diffs else float(np.mean(img_diffs)),
            "per_target_verdicts": {t: by_tgt[t]["verdict"] for t in target_datasets if t in by_tgt},
            "verdict": "Rejected" if any_rejected else ("Supported" if all_supported else "Inconclusive"),
        })
    return composite


def write_comparison_tables(rows: list[dict], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "bootstrap_comparison.csv"
    md_path = out_dir / "bootstrap_comparison.md"
    flat = []
    for r in rows:
        px = r.get("primary_pixel_ap_boot") or r["per_image_pixel_ap_boot"]
        pxc = r.get("primary_pixel_ap_cluster_boot") or r["per_image_pixel_ap_cluster_boot"]
        img = r["image_ap_boot"]
        flat.append({
            "baseline": r["baseline"],
            "fixed_base": r.get("baseline_fixed_checkpoint", False),
            "candidate": r["candidate"],
            "source": r.get("source_dataset", ""),
            "target": r["target_dataset"],
            "score_rule": r.get("score_rule", ""),
            "cohort": r.get("cohort", "all"),
            "seeds": ",".join(map(str, r.get("common_seeds", []))),
            "eff_pass": r.get("efficiency_pass", False),
            "dataset_px_ap_diff": r.get("dataset_pixel_ap_diff"),
            "px_ap_delta": px["mean_diff"],
            "px_ap_ci95": f"[{px['ci_low_95']:.3f}, {px['ci_high_95']:.3f}]" if px["ci_low_95"] is not None else "N/A",
            "px_ap_holm_p": r["holm_p_pixel_ap"],
            "px_cluster_ci95": f"[{pxc['ci_low_95']:.3f}, {pxc['ci_high_95']:.3f}]" if pxc["ci_low_95"] is not None else "N/A",
            "px_cluster_holm_p": r.get("holm_p_cluster_pixel_ap", "N/A"),
            "img_ap_delta": img["mean_diff"],
            "img_ap_status": img["status"],
            "img_ap_holm_p": r["holm_p_image_ap"] if img["status"] == "OK" else "N/A",
            "verdict_pixel_ap": r.get("verdict_pixel_ap", "N/A"),
            "verdict_cluster_pixel_ap": r.get("verdict_cluster_pixel_ap", "N/A"),
            "verdict_image_ap": r.get("verdict_image_ap", "N/A"),
            "verdict": r["verdict"],
        })

    if flat:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
            writer.writeheader()
            writer.writerows(flat)

        headers = list(flat[0].keys())
        lines = [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join("---" for _ in headers) + "|",
        ]
        for row in flat:
            lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        csv_path.write_text("", encoding="utf-8")
        md_path.write_text("No comparison rows.\n", encoding="utf-8")
    return csv_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize and run paired bootstrap aggregation over runs.jsonl.")
    parser.add_argument("--runs", type=Path, default=NEXTGEN_ROOT / "outputs" / "results" / "runs.jsonl")
    parser.add_argument("--compare", action="store_true", help="Compute paired Seed x Image/Cluster Bootstrap + Holm-Bonferroni")
    parser.add_argument("--baseline", type=str, default="A15_1View")
    parser.add_argument("--source_dataset", type=str, default=None)
    parser.add_argument("--target", type=str, default="MVTec")
    parser.add_argument("--targets", nargs="*", default=None, help="Optional multi-dataset targets for composite mean")
    parser.add_argument("--score_rule", type=str, default=None, choices=["cls_only", "hybrid", "industrial"])
    parser.add_argument("--candidates", nargs="*", default=None)
    parser.add_argument("--no_fixed_baseline", action="store_true")
    parser.add_argument("--cohort", type=str, default="all", choices=list(VALID_COHORTS))
    parser.add_argument("--family_size", type=int, default=len(PRE_REGISTERED_ABLATION_ARMS))
    parser.add_argument("--required_seeds", type=int, nargs="*", default=list(SEEDS))
    parser.add_argument("--n_resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--out_dir", type=Path, default=NEXTGEN_ROOT / "outputs" / "results")
    args = parser.parse_args()

    rows = summarize_runs(args.runs)
    if not args.compare:
        print(f"Total records: {len(rows)}")
        for r in rows:
            print(f"- {r['run_id']} [{r.get('status', 'COMPLETED')}] [{r['scope']}] {r['model_name']} ({r['source_dataset']} -> {r['target_dataset']}): {r['metrics']}")
        return 0

    req = None if not args.required_seeds else tuple(args.required_seeds)
    if args.targets:
        comp_summary = compare_composite_targets(
            rows,
            baseline_model=args.baseline,
            target_datasets=list(args.targets),
            source_dataset=args.source_dataset,
            score_rule=args.score_rule,
            candidate_models=args.candidates,
            allow_fixed_baseline=not args.no_fixed_baseline,
            n_resamples=args.n_resamples,
            seed=PRIMARY_SEED,
            required_seeds=req,
            cohort=args.cohort,
        )
        print(json.dumps({"composite_targets": args.targets, "composite": comp_summary}, indent=2))
        return 0
    comps = compare_arms(
        rows,
        baseline_model=args.baseline,
        target_dataset=args.target,
        source_dataset=args.source_dataset,
        score_rule=args.score_rule,
        candidate_models=args.candidates,
        allow_fixed_baseline=not args.no_fixed_baseline,
        n_resamples=args.n_resamples,
        seed=PRIMARY_SEED,
        required_seeds=req,
        pre_registered_family_size=int(args.family_size),
        cohort=args.cohort,
    )
    csv_p, md_p = write_comparison_tables(comps, args.out_dir)
    print(json.dumps({"csv": str(csv_p), "md": str(md_p), "comparisons": comps}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
