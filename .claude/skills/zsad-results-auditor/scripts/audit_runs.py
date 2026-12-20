#!/usr/bin/env python3
"""Audit ZSAD runs.jsonl outputs: 6-point integrity check + per-dataset gap vs ACD-CLIP N=2/N=3."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DATASET_ALIASES = {
    "MVTec": "MVTec",
    "Brain": "BrainMRI",
    "Liver": "Liver CT",
    "Retina": "Retina OCT",
    "Colon_clinicDB": "CVC-ClinicDB",
    "Colon_colonDB": "CVC-ColonDB",
    "Colon_Kvasir": "Colon-Kvasir",
}

MED6_ORDER = ["Brain", "Liver", "Retina", "Colon_clinicDB", "Colon_colonDB", "Colon_Kvasir"]
MED3_ORDER = ["Brain", "Liver", "Retina"]


def load_published_registry(registry_path: Path, mvtec_registry: Path | None = None) -> dict[tuple[str, str, str], tuple[float, float]]:
    """Load (method, dataset, level) -> (auc, ap) from published_reference_registry.csv."""
    ref: dict[tuple[str, str, str], tuple[float, float]] = {}
    if not registry_path.exists():
        raise FileNotFoundError(registry_path)
    with registry_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            method = row.get("method", "")
            if method in ("ACD-CLIP (N=2)", "ACD-CLIP (N=3)"):
                ref[(method, row["dataset"], row["level"])] = (
                    float(row["auc"]),
                    float(row["ap"]),
                )
    # The medical paper registry omits MVTec. Only append those two keys,
    # and never replace an existing reference or mask a missing medical row.
    if mvtec_registry is not None:
        with mvtec_registry.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["method"], row["dataset"], row["level"])
                if key[1:] != ("MVTec", "pixel") or key[0] not in ("ACD-CLIP (N=2)", "ACD-CLIP (N=3)"):
                    continue
                pair = (float(row["auc"]), float(row["ap"]))
                if ref.setdefault(key, pair) != pair:
                    raise ValueError(f"Conflicting MVTec reference for {key[0]}")
    for n in (2, 3):
        for level, datasets in (("pixel", ["MVTec", *MED6_ORDER]), ("image", MED3_ORDER)):
            for ds in datasets:
                if (f"ACD-CLIP (N={n})", DATASET_ALIASES[ds], level) not in ref:
                    raise ValueError(f"Missing reference N={n} {ds} {level}")
    return ref


def discover_arms(run_dir: Path) -> list[tuple[str, Path]]:
    """Find all arm directories containing runs.jsonl under run_dir."""
    if (run_dir / "runs.jsonl").exists():
        return [(run_dir.name, run_dir / "runs.jsonl")]
    arms = []
    for child in sorted(run_dir.iterdir()):
        if child.is_dir() and (child / "runs.jsonl").exists():
            arms.append((child.name, child / "runs.jsonl"))
    return arms


def parse_mode(run_id: str) -> str:
    if "domain_agnostic" in run_id:
        return "domain_agnostic"
    if "domain_acd" in run_id:
        return "domain_acd"
    return "other"


def audit_arm(arm_name: str, jsonl_path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    completed = [r for r in rows if r.get("status") == "COMPLETED"]
    failed = [r for r in rows if r.get("status") != "COMPLETED"]

    src_shas = {r.get("nextgen_src_sha256") for r in completed if r.get("nextgen_src_sha256")}
    clip_shas = {r.get("clip_sha256") for r in completed if r.get("clip_sha256")}
    epochs = {r.get("epoch") for r in completed if r.get("epoch") is not None}
    seeds = {r.get("seed") for r in completed if r.get("seed") is not None}
    strides = {r.get("pixel_stride") for r in completed if r.get("pixel_stride") is not None}
    eval_modes = {r.get("evaluator_mode") for r in completed if r.get("evaluator_mode")}
    thresholds = {r.get("metric_thresholds") for r in completed}

    # Index metrics by (mode, target_dataset, score_rule)
    metrics_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in completed:
        mode = parse_mode(r.get("run_id", ""))
        ds = r.get("target_dataset")
        rule = r.get("score_rule")
        if ds and rule and r.get("metrics"):
            metrics_map[(mode, ds, rule)] = r["metrics"]

    th_path = jsonl_path.parent / "checkpoints" / "train_history.json"
    th = json.loads(th_path.read_text(encoding="utf-8"))
    if not isinstance(th, list) or not th:
        raise ValueError(f"Missing training epochs: {th_path}")
    skips_total = 0
    for e in th:
        counts = {e[k] for k in ("nonfinite_skips", "non_finite_skips") if k in e}
        if len(counts) != 1 or any(type(c) is not int or c < 0 for c in counts):
            raise ValueError(f"Missing or inconsistent skips: {th_path}")
        skips_total += counts.pop()

    expected_ds = {"MVTec", *MED6_ORDER}
    present_acd = {ds for (m, ds, rule) in metrics_map if m == "domain_acd" and rule == "cls_only"}
    present_agn = {ds for (m, ds, rule) in metrics_map if m == "domain_agnostic" and rule == "cls_only"}

    checks = {
        "all_rows_completed": len(failed) == 0 and len(completed) > 0,
        "single_code_sha": len(src_shas) <= 1 and len(clip_shas) <= 1,
        "single_epoch_and_seed": len(epochs) == 1 and len(seeds) == 1,
        "exact_eval_protocol": strides == {1} and eval_modes == {"benchmark_exact"} and thresholds == {None},
        "complete_datasets_acd": expected_ds.issubset(present_acd),
        "complete_datasets_agnostic": expected_ds.issubset(present_agn),
        "zero_nonfinite_skips": skips_total == 0,
    }

    return {
        "arm": arm_name,
        "total_rows": len(rows),
        "completed_rows": len(completed),
        "epochs": sorted(epochs),
        "seeds": sorted(seeds),
        "skips_total": skips_total,
        "checks": checks,
        "metrics_map": metrics_map,
    }


def fmt_pair(auc: float | None, ap: float | None) -> str:
    if auc is None or ap is None:
        return "—"
    return f"{auc:.2f} / {ap:.2f}"


def render_report(arms_data: list[dict[str, Any]], ref: dict[tuple[str, str, str], tuple[float, float]]) -> str:
    lines: list[str] = ["# ZSAD Results Audit Report", ""]

    # 1. Integrity Checklist
    lines.append("## 1. 6-Point Integrity Checklist")
    lines.append("")
    lines.append("| Arm | Rows (OK/Tot) | Epoch | Seed | Nonfinite Skips | Protocol Exact | Code SHA | Datasets Complete | Verdict |")
    lines.append("|---|---:|---:|---:|---:|:---:|:---:|:---:|:---:|")
    for a in arms_data:
        c = a["checks"]
        ds_ok = c["complete_datasets_acd"] and c["complete_datasets_agnostic"]
        verdict = "PASS" if all(c.values()) else "WARN"
        lines.append(
            f"| `{a['arm']}` | {a['completed_rows']}/{a['total_rows']} | "
            f"{','.join(map(str, a['epochs']))} | {','.join(map(str, a['seeds']))} | "
            f"{a['skips_total'] if a['skips_total'] is not None else 'N/A'} | "
            f"{'PASS' if c['exact_eval_protocol'] else 'FAIL'} | "
            f"{'PASS' if c['single_code_sha'] else 'FAIL'} | "
            f"{'PASS' if ds_ok else 'FAIL'} | **{verdict}** |"
        )
    lines.append("")

    # 2. Per-dataset pixel breakdown for each mode
    for mode in ("domain_acd", "domain_agnostic"):
        lines.append(f"## 2. Per-Dataset Pixel Breakdown (`{mode}`)")
        lines.append("")
        arm_headers = " | ".join(f"{a['arm']}" for a in arms_data)
        arm_sep = " | ".join("---:" for _ in arms_data)
        lines.append(f"| Dataset | Published N=2 | Published N=3 | {arm_headers} | Δ vs Published N=2 (best AP) |")
        lines.append(f"|---|---:|---:|{arm_sep}|---:|")

        all_ds = ["MVTec", *MED6_ORDER]
        bottlenecks: list[tuple[float, str, float]] = []

        for ds in all_ds:
            alias = DATASET_ALIASES[ds]
            n2 = ref.get(("ACD-CLIP (N=2)", alias, "pixel"))
            n3 = ref.get(("ACD-CLIP (N=3)", alias, "pixel"))
            n2_str = fmt_pair(*n2) if n2 else "—"
            n3_str = fmt_pair(*n3) if n3 else "—"

            cells = []
            best_ap = None
            for a in arms_data:
                m = a["metrics_map"].get((mode, ds, "cls_only"))
                if m:
                    auc, ap = m.get("pixel_auroc"), m.get("pixel_ap")
                    cells.append(fmt_pair(auc, ap))
                    if ap is not None and (best_ap is None or ap > best_ap):
                        best_ap = ap
                else:
                    cells.append("—")

            delta_str = "—"
            if n2 and best_ap is not None:
                d_ap = best_ap - n2[1]
                delta_str = f"{d_ap:+.2f}"
                bottlenecks.append((d_ap, ds, best_ap))

            lines.append(f"| **{ds}** | {n2_str} | {n3_str} | {' | '.join(cells)} | {delta_str} |")
        lines.append("")

        if bottlenecks:
            bottlenecks.sort(key=lambda x: x[0])
            lines.append(f"**Top Pixel-AP Bottlenecks vs N=2 (`{mode}`):** " + ", ".join(
                f"{ds} ({d:+.2f})" for d, ds, _ in bottlenecks[:3]
            ))
            lines.append("")

    # 3. Med-3 Hybrid Image Breakdown
    lines.append("## 3. Med-3 Hybrid Image Breakdown (`0.5*det + 0.5*pmax`)")
    lines.append("")
    arm_headers = " | ".join(f"{a['arm']} (ACD)" for a in arms_data) + " | " + " | ".join(f"{a['arm']} (Agnostic)" for a in arms_data)
    arm_sep = " | ".join("---:" for _ in range(len(arms_data) * 2))
    lines.append(f"| Dataset | Published N=2 | Published N=3 | {arm_headers} |")
    lines.append(f"|---|---:|---:|{arm_sep}|")
    for ds in MED3_ORDER:
        alias = DATASET_ALIASES[ds]
        n2 = ref.get(("ACD-CLIP (N=2)", alias, "image"))
        n3 = ref.get(("ACD-CLIP (N=3)", alias, "image"))
        acd_cells = []
        agn_cells = []
        for a in arms_data:
            m_acd = a["metrics_map"].get(("domain_acd", ds, "hybrid"))
            m_agn = a["metrics_map"].get(("domain_agnostic", ds, "hybrid"))
            acd_cells.append(fmt_pair(m_acd.get("image_auroc"), m_acd.get("image_ap")) if m_acd else "—")
            agn_cells.append(fmt_pair(m_agn.get("image_auroc"), m_agn.get("image_ap")) if m_agn else "—")
        lines.append(f"| **{ds}** | {fmt_pair(*n2) if n2 else '—'} | {fmt_pair(*n3) if n3 else '—'} | {' | '.join(acd_cells)} | {' | '.join(agn_cells)} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ZSAD runs.jsonl outputs.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory with arm subdirs or runs.jsonl")
    parser.add_argument(
        "--registry",
        type=Path,
        default=next(p for p in Path(__file__).resolve().parents if (p / "references/published_reference_registry.csv").is_file()) / "references" / "published_reference_registry.csv",
        help="Path to published_reference_registry.csv",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save Markdown report")
    parser.add_argument("--mvtec-registry", type=Path, help="Supplement MVTec only if absent")
    args = parser.parse_args()

    arms = discover_arms(args.run_dir)
    if not arms:
        raise SystemExit(f"No runs.jsonl found under {args.run_dir}")

    ref = load_published_registry(args.registry, args.mvtec_registry)
    arms_data = [audit_arm(name, path) for name, path in arms]
    report = render_report(arms_data, ref)
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"\nSaved audit report to: {args.out}")


    if not arms_data or any(a["skips_total"] for a in arms_data):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
