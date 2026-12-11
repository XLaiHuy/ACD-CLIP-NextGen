---
name: zsad-benchmark
description: Standardized ZSAD benchmark and CPU validation launcher that records provenance, exact metrics (stride=1, thresholds=None), GFLOPs, FPS, and Paired Seed x Image Bootstrap statistics into outputs/results/runs.jsonl.
---

# ZSAD Benchmark Skill

## Rules
1. Always execute via `nextgen_acd_clip/.venv/Scripts/python.exe`.
2. Every run MUST log to `outputs/results/runs.jsonl` with:
   - `run_id`, `timestamp`, `scope` (`CPU_MINIBATCH_FORENSIC_CONTROL`, `CPU_PROTOTYPE_BENCHMARK`, `CROSS_INDUSTRIAL_DEV`, or `LOCKED_TARGET_EVAL`)
   - `model_name`, `source_dataset`, `target_dataset`, `seed`, `num_threads`, `epoch`
   - `metric_thresholds=None`, `pixel_stride=1`, `score_rule` (`cls_only` or `hybrid`)
   - `git_sha` & `code_sha256` / `clip_sha256`
   - `metrics` (`pixel_auroc`, `pixel_ap`, `image_auroc`, `image_ap`, `pro`, `ece`, `gflops`, `fps`, `ms_per_img`, `peak_ram_mb`, `trainable_params`)
3. Never evaluate or select checkpoints/hyperparameters on `Medical-6` during architecture tuning.

## Commands
- Run standardized single evaluation / benchmark:
  `nextgen_acd_clip\.venv\Scripts\python.exe skills/zsad-benchmark/scripts/run_benchmark.py --help`
- Aggregate `runs.jsonl` with Paired Seed x Image Bootstrap & Holm-Bonferroni:
  `nextgen_acd_clip\.venv\Scripts\python.exe skills/zsad-benchmark/scripts/aggregate_runs.py --help`
