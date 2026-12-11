# Phase 1A Forensic Reproduction Audit Report (`upupmake/ACD-CLIP` commit `2685a66`)

> [!IMPORTANT]
> **Exploratory Scope & Holdout Separation Disclosure:**
> All live CPU controls executed in `scripts/run_phase1a_forensics.py` (`scope = "CPU_MINIBATCH_FORENSIC_CONTROL"`, 44 total images: `Liver=12`, `Retina=12`, `Brain=12`, `Colon_colonDB=8`) are **EXPLORATORY DIAGNOSTICS**. Because blur-policy behavior on `Liver`/`Retina`/`Colon_colonDB` motivated `ScaleAdaptiveDualKernelDecoder` (whose threshold anchor `a_ref = 0.03` is set strictly from source `VisA` defect area statistics, mean `1.00%`), all 44 Phase-1A image paths are explicitly registered in `src/config.py:PHASE1A_EXPLORATORY_IMAGE_IDS`. Upstream Medical-6 manifests lack verified patient/video provenance metadata (`extract_cluster_id` is a filename stem-prefix proxy only). Under `frozen_plan.md`, all Phase-3 GPU evaluations on `Medical-6` therefore report **three** cohorts: (1) `Medical-6 (Full Protocol, N=9,005)`, (2) `image_exclusion_sensitivity` (excluding the exact 44 explored paths, `N=8,961`), and (3) `cluster_disjoint_holdout` (conservatively excluding all rows sharing a stem-prefix proxy cluster OR $32\times 32$ grayscale correlation $r \ge 0.95$ with any Phase-1A exploratory image).
> Furthermore, the `MVTec E1` vs `VisA E7/A15` slice control below did not match training horizon or loss recipe (`E1` vs `E7/A15`), so matched-recipe source causality (`VisA` vs `MVTec` at identical `E*` & hyperparameters) is deferred to the Phase-3 GPU bidirectional experiment.

---

## 1. Exploratory Forensic Resolution of the ~10% Reproduction Gap

Inspecting upstream `code/` (`commit 2685a66`) alongside `ACD-CLIP-Plus` audit records and controlled CPU slices points to **four overlapping factors**:

### Factor #1: Source Domain Mismatch (`VisA` vs `MVTec`)
- **Code Evidence:** `2685a66:train.py#L116` sets `--dataset="VisA"` as CLI default (`2,162` images skewed toward rigid PCBs and dry macaroni/fryum).
- **Exploratory CPU Slice Observation (`phase1a_forensic_results.json` & `runs.jsonl`):** Evaluating `MVTec_all_supervised` E1 (`mvtec_source_E1.pth`) vs `VisA` E7 (`visa_source_E7.pth`) and `VisA` A15 (`family_safe_A15.pth`) on the exploratory `Liver` micro-lesion slice (`≤ 1.5%` area):
  - `VisA E7`: `99.20%` Pixel AUROC / **`4.77%` Pixel AP**, `77.78%` Image AUROC / `70.28%` Image AP
  - `VisA A15`: `99.44%` Pixel AUROC / **`5.46%` Pixel AP**, `58.33%` Image AUROC / `64.03%` Image AP
  - `MVTec E1`: `99.29%` Pixel AUROC / **`35.13%` Pixel AP**, **`91.67%` Image AUROC / `91.51%` Image AP**
  *(Exploratory hypothesis to test with matched epoch/recipe on Phase-3 GPU: MVTec source features transfer stronger to low-contrast `Liver CT` than VisA.)*

### Factor #2: Per-Target Oracle Epoch Selection in `2685a66:test.py` (Winner's Curse)
- **Code Evidence:** `2685a66:test.py#L122-L131` iterates `for file in glob(args.save_path + "/adapter_*.pth")` directly over each target test dataset without an independent validation split.
- **Verified Registry Comparison (`code/audit/OUR_RESULTS_AUDIT.md#L84-L92` & `#L209-L216`):**
  - **Retrospective Per-Dataset Best (6-Medical Mean):** **`91.19%` AUROC / `43.70%` AP** (matches/beats published `ACD-CLIP N=3` mean **`91.55%` AUROC / `43.03%` AP** recomputed from `published_reference_registry.csv`).
  - **Single Universal Checkpoint (`A15`, `stride=1` exact):** **`91.25%` AUROC / `39.47%` AP** (`ACD-CLIP-Plus/README.md#L282`); (`Phase 2B E10`, `stride=4`): `90.98%` AUROC / `40.35%` AP.
  - Thus, test-set per-target epoch selection accounts for **`~3.3–4.2 pp` apparent AP inflation** across heterogeneous organs.

### Factor #3: Pre-Upsample `9×9 (sigma=1.5)` Grid Blur Erasure & `N_groups` Fragmentation
- **Code Evidence:** `2685a66:model/adapter.py#L230-L246` applies `gaussian_blur2d(9×9, sigma=1.5)` for Medical *before* `F.interpolate(..., size=518)` on the `37×37` grid (`14 px/patch` $\implies 126\times 126\text{ px}$ effective blur, $\sigma = 21\text{ px}$).
- **Analytical Peak Attenuation (`blur_peak_retention_theory`):** On a `37×37` grid, a `13`-patch lesion (`0.95%` area) loses **`40.2%`** of its peak amplitude under `9×9 (sigma=1.5)` (retaining `0.598`), whereas `3×3 (sigma=0.6)` retains **`1.000`** and `dual_3x3_7x7` retains **`0.879`**.
- **Exploratory CPU Slice Evidence (Identical Forward Features, `runs.jsonl`):**

| Model & Exploratory Slice | `blur_9x9_s15` (AUC / AP) | `dual_3x3_7x7` (AUC / AP) | `blur_3x3_s06` (AUC / AP) | `no_blur` (AUC / AP) | `binned thresholds=1000` (AUC / AP) |
|---|---:|---:|---:|---:|---:|
| **`A15` — `Liver` ($\le 1.5\%$)** | 99.44 / **5.46** | 99.76 / **14.41** (`+8.95`) | 99.82 / **22.96** (`+17.50`) | 99.82 / 25.36 | 98.66 / 5.41 |
| **`E09` — `Liver` ($\le 1.5\%$)** | 98.68 / **2.09** | 99.41 / **4.77** (`+2.68`) | 99.58 / **6.95** (`+4.86`) | 99.62 / 11.03 | 78.79 / 1.34 |
| **`A15` — `Retina`** | 95.21 / **61.89** | 94.77 / 59.31 | 94.34 / 57.33 | 93.23 / 53.34 | 50.70 / **10.04** (`-51.85`) |
| **`E09` — `Retina`** | 96.20 / **70.52** | 95.49 / 67.03 | 94.78 / 64.13 | 93.30 / 58.21 | 52.31 / **12.97** (`-57.55`) |
| **`A15` — `Colon_colonDB`** | 75.66 / **28.62** | 74.44 / 27.66 | 73.56 / 26.97 | 72.23 / 25.64 | 58.65 / **17.09** (`-11.53`) |

  *Decoder Design Justification:* Phase-2 `ScaleAdaptiveDualKernelDecoder` blends `3×3` and `7×7` kernels using an amplitude-invariant effective spatial area ratio anchored at `a_ref = 0.03` derived strictly from source `VisA` training defect sizes (`mean = 1.00%`), never tuned on Medical-6.

- **Published `N_groups` Trade-Off (`published_reference_registry.csv`):**
  - `N=2`: Med-6 Mean **`92.32% / 46.78%`**, Retina AP **`66.2%`**, Brain AP `55.6%`, Liver AP `8.8%`
  - `N=3`: Med-6 Mean **`91.55% / 43.03%`**, Retina AP **`50.9%`** (`-15.3 pp`), Brain AP `53.0%`, Liver AP `7.5%`
  - `N=4` (CLI default `2685a66:train.py#L125`): Med-6 Mean **`91.03% / 44.80%`**, Retina AP **`48.2%`** (`-18.0 pp`), Brain AP **`61.0%`**, Liver AP `6.8%`
  - `N=6`: Med-6 Mean **`88.78% / 41.00%`**, Retina AP `48.7%`, Brain AP `56.1%`, Liver AP `6.2%`

### Factor #4: Protocol & Engineering Bugs Already Verified
- **`thresholds=1000` Collapse:** Confirmed above on identical `E09` `Retina` predictions (`96.20/70.52 -> 52.31/12.97`) and `A15` `Retina` (`95.21/61.89 -> 50.70/10.04`).
- **Upstream `2685a66:dataset/info.py` Bugs:** Missing `/test` suffix on MedAD (`Brain_AD`, `Liver_AD`, `Retina_RESC_AD`) and `"Colon_Kvasir": ["Kvasir"]` key mismatch (`2685a66:dataset/info.py#L2-L21`).
- **AMP FP16 Norm-Rescale Overflow:** Fixed via FP32 rescale guard in `ACD-CLIP-Plus/model/adapter.py#L312-L320` and preserved with smooth RMS-bounded scaling in `src/model.py:_apply_dw_stage`.
