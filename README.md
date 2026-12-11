# ACD-CLIP-NextGen (`v10-CleanCore` & `v10-Balanced-PeerCLIP`)

Parameter-efficient Cross-Domain Zero-Shot Anomaly Detection (`VisA` -> `MVTec-AD` & `Medical-6`) built on frozen OpenAI CLIP `ViT-L/14@336px` (`518x518`, `37x37` patch tokens).

## Highlights

- **6.61x Parameter Reduction:** `1,679,753` trainable parameters vs `11,110,000` in original `ACD-CLIP`, with **0 per-image Text Encoder calls** during evaluation (cached prototypes).
- **Post-LN Symmetric Trust-Region Heads (`Tanh`):** Retains `100%` of frozen CLIP projection `u_base = LN(h W_0)` plus a bounded symmetric residual branch (`nl_gate_max=0.30`, `tanh` across all 3 seg/det stages) to eliminate OOD directional drift on medical scans.
- **Gram-Schmidt Ortho-Axis + Decoupled `Det`:** Orthogonal defect direction in segmentation (`unit_axis_seg_head` + `ortho_seg_diff`) with `Tri-Evidence Det` (`--no-det_seg_peak_fusion`) so noisy pixel peaks do not corrupt image-level AUROC.
- **Clean Generalization Recipe (`v10-CleanCore`, Step 1):** `Focal + Squared Dice` applied across **both normal and anomalous** scans (`--no-use_pos_only_dice`), smooth calibration bounds (`--smooth_calib_bounds`, `max_bias=0.25`, `calib_lr=5e-4`, `anchor_calib`), `text_levels=[4,8,12]`, `phys_aug_prob=0.25`, and true achromatic `RandomGrayscale(p=0.20)` placed after `ColorJitter`.
- **0-Param Non-Local Peer Centering (`v10-Balanced-PeerCLIP`, Step 2 Ablation):** Causal per-image (`B=1`) suppression of repeating distant background/anatomical contours using frozen Block-24 CLIP patch similarities (`0` extra trainable parameters).

## Trainable Parameter Breakdown (`1,679,753` Total)

| Module | Trainable Params | Notes |
|---|---:|---|
| `clip_anchored_heads` | `1,217,012` | Dual Stage-wise `Seg` / `Det` Post-LN Tanh heads |
| `compact_qk_and_dcs` | `243,855` | Dynamic Fusion Gate (`DFG`) across `[4,8,12]` & `[8,16,24]` |
| `dw_rep_conv_lora` | `127,488` | Depthwise RepConv spatial LoRA + sink detector |
| `internal_text` | `86,784` | Internal `TextLoRA` + soft prompts |
| `task_layer_norms` | `4,608` | Output LayerNorm projections |
| `vpr_gates` | `6` | Bounded stage mixing gates |
| `Non-Local Peer Centering` | `0` | Frozen Block-24 peer baseline (Step 2) |
| **Total (`total_trainable`)** | **`1,679,753`** | **Identical for Step 1 (`CleanCore`) and Step 2 (`+Peer`)** |

## Repository Structure

```text
ACD-CLIP-NextGen/
├── .gitignore
├── README.md
├── requirements.txt
├── src/                        # Model, heads, dataset/aug, AMP train & lossless eval
├── skills/zsad-benchmark/      # Benchmark CLI & pre-registered ablation arms (A5_full)
├── deploy/                     # Kaggle Free GPU runner (kaggle_v10_runner.ipynb)
├── tests/                      # CPU unit & regression suites (v4 -> v10)
├── scripts/                    # Forensics & CPU validation utilities
├── hooks/                      # Static code quality checks (check_code.py)
├── docs/                       # Architecture & audit notes
└── outputs/                    # Lightweight experiment logs (.json, .jsonl, .md, .csv)
```

## Quick Start on Kaggle Free GPU (`T4 x2` / `P100` 16GB)

1. Import [`deploy/kaggle_v10_runner.ipynb`](deploy/kaggle_v10_runner.ipynb) into Kaggle and set **Accelerator = `GPU P100` or `GPU T4 x2`**, **Internet = ON**, **Persistence = Files only**.
2. Optionally attach `MedAD` (`Brain_AD`, `Liver_AD`, `Retina_RESC_AD`) and `Colon` (`CVC-ColonDB`, `CVC-ClinicDB`, `Kvasir`) via **+ Add Input** for blind `Medical-6` evaluation in Cell 6 (`CLIP`, `VisA`, `MVTec-AD`, and repos auto-download/auto-link in Cell 3).
3. Run the 2-step Q1 ablation:
   - **Step 1 (`RUN_STEP = 'step1_clean_core'`):** Train `VisA` (`12` epochs) -> Dev `MVTec-AD` -> flip `RUN_MEDICAL6 = True` if Dev passes.
   - **Step 2 (`RUN_STEP = 'step2_peer_centering'`):** Run Cell 4–6 to measure exact `Δ` from `Non-Local Peer Centering` and export `.zip` results.

## Local CPU Verification

```powershell
.\.venv\Scripts\python.exe hooks/check_code.py --scan-all
.\.venv\Scripts\python.exe -m pytest tests/test_v10_balanced.py tests/test_v4_refinements.py -v
.\.venv\Scripts\python.exe ..\ACD-CLIP-Plus\docs\research_workflow\snapshot_sources.py --check
```

## GitFlow Workflow

- `main`: Stable, verified baseline (`v10-CleanCore` + `v10-Balanced-PeerCLIP` + Kaggle runner).
- `dev`: Integration branch created from `main`.
- Feature / experiment branches: always branch off `dev` (`git checkout -b feat/<name>` or `exp/<name>`) and merge back via PR to `dev` -> `main` after CPU & Dev-gate verification.
