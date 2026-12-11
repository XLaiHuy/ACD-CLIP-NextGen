# SparseSub-ProtoCoPS-ACD-CLIP (`nextgen_acd_clip`)

Pure-Vision Dual-Efficiency ZSAD (`1,946,908` trainable params / `~1.95M` vs `14,102,031` in `ACD-CLIP++`). Read `docs/dataset_card.md` and `frozen_plan.md` before modifying data, model, or evaluation code.

## Commands
- Verify integrity: `nextgen_acd_clip\.venv\Scripts\python.exe scripts/verify_data_integrity.py`
- Run AST guard: `nextgen_acd_clip\.venv\Scripts\python.exe hooks/check_code.py --scan-all`
- Run unit/parity/backward tests: `nextgen_acd_clip\.venv\Scripts\pytest.exe tests -v`
- Run Phase 1A CPU forensics: `nextgen_acd_clip\.venv\Scripts\python.exe scripts/run_phase1a_forensics.py`
- Run Phase 2 CPU validation: `nextgen_acd_clip\.venv\Scripts\python.exe scripts/run_phase2_cpu_validation.py`

## Mandatory Scientific Rules
- **Single Seed Source:** `PRIMARY_SEED = 0`, `SEEDS = (0, 1, 2)`, `NUM_THREADS = 4` are defined ONLY in `src/config.py`. Never hardcode numeric seeds elsewhere.
- **Single Split Location:** Dataset loading/splitting lives ONLY in `src/data.py`. Never split outside `src/data.py`.
- **Exact Metrics Only:** Use `benchmark_exact` (`metric_thresholds=None`, `pixel_stride=1`). Never use binned `thresholds=1000` or `pixel_stride > 1` for reporting. Log `cls_only` and `hybrid` separately.
- **Zero Medical-6 Tuning Leakage:** Never tune architecture, keep-ratios, or select epochs `E*` using `Medical-6` (`Brain, Liver, Retina, Colon_clinicDB, Colon_colonDB, Colon_Kvasir`). Lock `E*` on Cross-Industrial Dev (`VisA <-> MVTec`) using 100% source training data.
- **Immutable Reference Baseline:** Never edit `../ACD-CLIP-Plus/`, `../thesis-v1.0.2/`, or `../code/`. Verify via `ACD-CLIP-Plus/docs/research_workflow/snapshot_sources.py --check`.
- **Provenance:** Every reported number must trace to `outputs/results/runs.jsonl` or `outputs/audit/*.json` with explicit scope (`CPU_MINIBATCH_FORENSIC_CONTROL` vs `CPU_PROTOTYPE_BENCHMARK` vs full GPU).

## Manual tests (Verified by `scripts/verify_data_integrity.py`)
- `VisA.jsonl`: `2,162` rows (`962` normal, `1,200` anomalous, `12` classes), `0` missing, `0` placeholders, `1,200` non-255 positive masks (`mask > 0` required).
- `Medical-6`: `Brain` (`3,715`: `640/3,075`), `Liver` (`1,493`: `833/660`, mean raw mask area `0.0088`), `Retina` (`1,805`: `1,041/764`), `Colon_clinicDB` (`612`), `Colon_colonDB` (`380`), `Colon_Kvasir` (`1,000`); `0` missing, `0` placeholders.
- Cross-split dedup: `0` exact SHA-256 and `0` near-duplicates (`r >= 0.95`) between `VisA` and `Medical-6`.
- `MVTec_all_supervised` (`5,354` rows) overlaps `1,725/1,725` with `MVTec` (`3,629` `train/good` missing locally); `MVTec` locally contains `1,725` `1,709`-byte zero-variance dummy PNGs (`assert_dataset_non_placeholder` guards against silent dummy runs).
- `ViT-L-14-336px.pt` SHA-256: `3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`.
