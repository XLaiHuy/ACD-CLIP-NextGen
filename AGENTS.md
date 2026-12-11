# Agent Operating Rules (`SparseSub-ProtoCoPS-ACD-CLIP`)

Mirror of `CLAUDE.md` (< 200 lines). Core rule: **Vibe at execution, NEVER vibe at evidence.**

## Hard Guardrails (Enforced by `hooks/check_code.py`)
1. `SEED` / `SEEDS` / `NUM_THREADS` live ONLY in `src/config.py`.
2. Dataset manifests & splitting live ONLY in `src/data.py`.
3. Final evaluation uses ONLY `benchmark_exact` (`metric_thresholds=None`, `pixel_stride=1`).
4. `src/train.py` and tuning scripts NEVER reference `Medical-6` (`Brain, Liver, Retina, Colon_clinicDB, Colon_colonDB, Colon_Kvasir`).
5. Never mutate `../ACD-CLIP-Plus`, `../thesis-v1.0.2`, or `../code`.
6. Never cite papers without verifying against `outputs/literature/verified_arxiv_metadata.json`, and never report numbers absent from `outputs/results/runs.jsonl` or `outputs/audit/*.json`.

## Manual tests (Verified Invariants)
- `VisA`: `2,162` real images (`962` normal, `1,200` anomalous), `1,200` non-255 positive masks.
- `Medical-6` real images: `Brain=3,715`, `Liver=1,493` (mean mask area `0.0088`), `Retina=1,805`, `Colon_clinicDB=612`, `Colon_colonDB=380`, `Colon_Kvasir=1,000`.
- `VisA` vs `Medical-6`: `0` exact SHA-256 matches, `0` near-duplicates (`r >= 0.95`).
- Local `data/mvtec_ad/`: `1,725` `1,709`-byte zero-variance dummy PNGs (`assert_dataset_non_placeholder` blocks accidental evaluation until real MVTec AD is mounted on GPU); `MVTec_all_supervised` overlaps `1,725/1,725` with `MVTec` (`3,629` `train/good` absent locally).
- `ViT-L-14-336px.pt` SHA-256: `3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`.
