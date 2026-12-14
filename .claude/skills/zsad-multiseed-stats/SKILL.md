---
name: zsad-multiseed-stats
description: Enforce 2-phase seed discipline (1-seed s0 screening, 3-seed s0/s1/s2 confirmation on the winning arm) to prevent Winner's curse, computing mean ± std and paired seed-wise deltas across runs.jsonl files.
---

# ZSAD Multi-Seed Stats Skill

Use this skill to prevent multiple-testing bias and Winner's curse before claiming a final model improvement.

## 2-Phase Seed Rule (Credit-Aware)
1. **Screening phase (`s0` only):** Compare candidate ideas/ablations (e.g., A1 vs A2 vs A3) on `seed=0` to save L4 GPU credits. Do NOT claim a final paper win from 1 seed alone.
2. **Confirmation phase (`s0, s1, s2`):** Run **only the single winning arm** (and its direct control if paired) on seeds `0, 1, 2`. Report **all** planned seeds—never drop a bad seed.

## Commands
- Summarize multi-seed `runs.jsonl` files for a winning arm:
  ```powershell
  .venv\Scripts\python.exe skills/zsad-multiseed-stats/scripts/multiseed_stats.py --candidate outputs/s0/runs.jsonl outputs/s1/runs.jsonl outputs/s2/runs.jsonl --mode domain_acd
  ```
- Compare paired seeds against a baseline arm:
  ```powershell
  .venv\Scripts\python.exe skills/zsad-multiseed-stats/scripts/multiseed_stats.py --candidate cand_s0/runs.jsonl cand_s1/runs.jsonl cand_s2/runs.jsonl --baseline base_s0/runs.jsonl base_s1/runs.jsonl base_s2/runs.jsonl --mode domain_acd
  ```
