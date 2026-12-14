---
name: zsad-results-auditor
description: Audit ZSAD experiment outputs (runs.jsonl) with per-dataset breakdowns against published ACD-CLIP N=2/N=3 baselines, bottleneck ranking, and a 6-point scientific integrity checklist before reporting results.
---

# ZSAD Results Auditor Skill

Use this skill after any training/evaluation run finishes (or before writing conclusions/paper tables) to avoid cherry-picking, protocol mixing, or missing dataset bottlenecks.

## Rules
1. Every reported number MUST trace back to a `COMPLETED` row in `runs.jsonl`.
2. Never mix `domain_acd` and `domain_agnostic` rows in the same comparison table.
3. Always inspect **per-dataset** pixel & image gaps against `ACD-CLIP (N=2)` and `ACD-CLIP (N=3)` before proposing the next architecture change.
4. Report any failed audit check explicitly; if an audit check fails, mark the result `INCONCLUSIVE / NEEDS_FIX`.

## Commands
- Audit an entire multi-arm output directory (e.g., `outputs/v12_n2_lightning_run1`):
  ```powershell
  .venv\Scripts\python.exe skills/zsad-results-auditor/scripts/audit_runs.py --run-dir outputs/v12_n2_lightning_run1
  ```
- Audit and save a Markdown report:
  ```powershell
  .venv\Scripts\python.exe skills/zsad-results-auditor/scripts/audit_runs.py --run-dir outputs/v12_n2_lightning_run1 --out outputs/v12_n2_lightning_run1/audit_report.md
  ```
