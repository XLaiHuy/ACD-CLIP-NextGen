#!/usr/bin/env python3
"""Multi-seed aggregation and paired seed-wise decision rule for ZSAD runs.jsonl."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


MED6 = ["Brain", "Liver", "Retina", "Colon_clinicDB", "Colon_colonDB", "Colon_Kvasir"]
MED3 = ["Brain", "Liver", "Retina"]


def _mode_match(run_id: str, mode: str) -> bool:
    if mode == "domain_agnostic":
        return "domain_agnostic" in run_id
    return "domain_acd" in run_id and "domain_agnostic" not in run_id


def load_seed_summary(jsonl_paths: list[Path], mode: str) -> dict[int, dict[str, float]]:
    """Return seed -> macro/per-dataset metrics dict from one or more runs.jsonl files."""
    by_seed: dict[int, dict[tuple[str, str], dict[str, Any]]] = {}
    for p in jsonl_paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "COMPLETED":
                continue
            if not _mode_match(r.get("run_id", ""), mode):
                continue
            seed = r.get("seed")
            ds = r.get("target_dataset")
            rule = r.get("score_rule")
            m = r.get("metrics") or {}
            if seed is None or not ds or not rule or not m:
                continue
            by_seed.setdefault(int(seed), {})[(ds, rule)] = m

    out: dict[int, dict[str, float]] = {}
    for seed, table in sorted(by_seed.items()):
        s: dict[str, float] = {}
        if ("MVTec", "cls_only") in table:
            s["MVTec_px_auroc"] = float(table[("MVTec", "cls_only")]["pixel_auroc"])
            s["MVTec_px_ap"] = float(table[("MVTec", "cls_only")]["pixel_ap"])
        med6_auroc = [table[(d, "cls_only")]["pixel_auroc"] for d in MED6 if (d, "cls_only") in table]
        med6_ap = [table[(d, "cls_only")]["pixel_ap"] for d in MED6 if (d, "cls_only") in table]
        if len(med6_auroc) == len(MED6):
            s["Med6_px_auroc"] = sum(med6_auroc) / len(MED6)
            s["Med6_px_ap"] = sum(med6_ap) / len(MED6)
        med3_auroc = [table[(d, "hybrid")]["image_auroc"] for d in MED3 if (d, "hybrid") in table]
        med3_ap = [table[(d, "hybrid")]["image_ap"] for d in MED3 if (d, "hybrid") in table]
        if len(med3_auroc) == len(MED3):
            s["Med3_img_auroc"] = sum(med3_auroc) / len(MED3)
            s["Med3_img_ap"] = sum(med3_ap) / len(MED3)
        out[seed] = s
    return out


def mean_std(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    mu = sum(vals) / n
    if n < 2:
        return mu, 0.0
    var = sum((v - mu) ** 2 for v in vals) / (n - 1)
    return mu, math.sqrt(var)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate multi-seed ZSAD metrics and paired deltas.")
    parser.add_argument("--candidate", type=Path, nargs="+", required=True, help="Candidate runs.jsonl files")
    parser.add_argument("--baseline", type=Path, nargs="*", default=[], help="Optional baseline runs.jsonl files")
    parser.add_argument("--mode", choices=["domain_acd", "domain_agnostic"], default="domain_acd")
    parser.add_argument("--expected-seeds", type=str, default="0,1,2", help="Comma-separated expected seeds")
    args = parser.parse_args()

    expected = [int(x.strip()) for x in args.expected_seeds.split(",") if x.strip()]
    cand = load_seed_summary(args.candidate, args.mode)
    base = load_seed_summary(args.baseline, args.mode) if args.baseline else {}

    missing = [s for s in expected if s not in cand]
    print(f"# Multi-Seed Summary (`{args.mode}`)\n")
    print(f"- **Found candidate seeds:** {sorted(cand.keys())}")
    if missing:
        print(f"- **Seed Gate:** `INCOMPLETE` (missing seeds {missing} from expected {expected}; do NOT claim final confirmation yet)\n")
    else:
        print(f"- **Seed Gate:** `PASS` (all expected seeds {expected} present)\n")

    metrics_keys = ["MVTec_px_auroc", "MVTec_px_ap", "Med6_px_auroc", "Med6_px_ap", "Med3_img_auroc", "Med3_img_ap"]
    print("| Metric | Seeds (n) | Mean ± Std | Min / Max |" + (" Paired Δ vs Baseline |" if base else ""))
    print("|---|---:|---:|---:|" + ("---:|" if base else ""))

    for k in metrics_keys:
        vals = [cand[s][k] for s in sorted(cand) if k in cand[s]]
        if not vals:
            continue
        mu, sd = mean_std(vals)
        row = f"| `{k}` | {len(vals)} | {mu:.2f} ± {sd:.2f} | {min(vals):.2f} / {max(vals):.2f} |"
        if base:
            common = [s for s in sorted(cand) if s in base and k in cand[s] and k in base[s]]
            if common:
                deltas = [cand[s][k] - base[s][k] for s in common]
                d_mu, d_sd = mean_std(deltas)
                row += f" {d_mu:+.2f} ± {d_sd:.2f} (n={len(common)}) |"
            else:
                row += " — |"
        print(row)


if __name__ == "__main__":
    main()
