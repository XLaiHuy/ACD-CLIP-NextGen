# ZSAD Results Audit Report

## 1. 6-Point Integrity Checklist

| Arm | Rows (OK/Tot) | Epoch | Seed | Nonfinite Skips | Protocol Exact | Code SHA | Datasets Complete | Verdict |
|---|---:|---:|---:|---:|:---:|:---:|:---:|:---:|
| `v12_n2_core` | 43/43 | 12 | 0 | 0 | PASS | PASS | PASS | **PASS** |
| `v12_n2_peer` | 43/43 | 12 | 0 | 0 | PASS | PASS | PASS | **PASS** |
| `v12_n2_posthoc_peer` | 42/42 | 12 | 0 | N/A | PASS | PASS | PASS | **PASS** |

## 2. Per-Dataset Pixel Breakdown (`domain_acd`)

| Dataset | ACD-CLIP N=2 | ACD-CLIP N=3 | v12_n2_core | v12_n2_peer | v12_n2_posthoc_peer | Best Arm ΔAP vs N=2 |
|---|---:|---:|---: | ---: | ---:|---:|
| **MVTec** | — | — | 90.22 / 42.24 | 89.63 / 40.96 | 90.35 / 42.11 | — |
| **Brain** | 96.60 / 55.60 | 95.30 / 53.00 | 95.66 / 53.44 | 95.61 / 52.55 | 95.83 / 54.44 | -1.16 |
| **Liver** | 97.30 / 8.80 | 97.20 / 7.50 | 97.12 / 8.30 | 96.98 / 7.51 | 97.05 / 8.28 | -0.50 |
| **Retina** | 96.10 / 66.20 | 93.70 / 50.90 | 93.77 / 53.40 | 93.57 / 50.87 | 93.87 / 53.70 | -12.50 |
| **Colon_clinicDB** | 90.40 / 53.50 | 89.20 / 54.00 | 89.57 / 56.10 | 89.64 / 56.18 | 89.50 / 56.64 | +3.14 |
| **Colon_colonDB** | 85.00 / 35.90 | 85.10 / 32.60 | 82.70 / 33.37 | 83.88 / 34.56 | 82.81 / 34.28 | -1.34 |
| **Colon_Kvasir** | 88.50 / 60.70 | 88.80 / 60.20 | 87.69 / 58.59 | 88.13 / 59.23 | 87.48 / 58.34 | -1.47 |

**Top Pixel-AP Bottlenecks vs N=2 (`domain_acd`):** Retina (-12.50), Colon_Kvasir (-1.47), Colon_colonDB (-1.34)

## 2. Per-Dataset Pixel Breakdown (`domain_agnostic`)

| Dataset | ACD-CLIP N=2 | ACD-CLIP N=3 | v12_n2_core | v12_n2_peer | v12_n2_posthoc_peer | Best Arm ΔAP vs N=2 |
|---|---:|---:|---: | ---: | ---:|---:|
| **MVTec** | — | — | 90.21 / 42.53 | 89.62 / 41.26 | 90.33 / 42.38 | — |
| **Brain** | 96.60 / 55.60 | 95.30 / 53.00 | 95.64 / 54.98 | 95.55 / 53.27 | 95.81 / 55.64 | +0.04 |
| **Liver** | 97.30 / 8.80 | 97.20 / 7.50 | 97.05 / 8.61 | 96.90 / 7.60 | 96.99 / 8.62 | -0.18 |
| **Retina** | 96.10 / 66.20 | 93.70 / 50.90 | 93.19 / 50.59 | 93.17 / 48.72 | 93.30 / 51.02 | -15.18 |
| **Colon_clinicDB** | 90.40 / 53.50 | 89.20 / 54.00 | 89.21 / 54.27 | 89.31 / 54.57 | 89.14 / 55.00 | +1.50 |
| **Colon_colonDB** | 85.00 / 35.90 | 85.10 / 32.60 | 81.99 / 32.13 | 83.28 / 33.28 | 82.10 / 33.05 | -2.62 |
| **Colon_Kvasir** | 88.50 / 60.70 | 88.80 / 60.20 | 86.91 / 56.47 | 87.45 / 57.32 | 86.68 / 56.35 | -3.38 |

**Top Pixel-AP Bottlenecks vs N=2 (`domain_agnostic`):** Retina (-15.18), Colon_Kvasir (-3.38), Colon_colonDB (-2.62)

## 3. Med-3 Hybrid Image Breakdown (`0.5*det + 0.5*pmax`)

| Dataset | ACD-CLIP N=2 | ACD-CLIP N=3 | v12_n2_core (ACD) | v12_n2_peer (ACD) | v12_n2_posthoc_peer (ACD) | v12_n2_core (Agnostic) | v12_n2_peer (Agnostic) | v12_n2_posthoc_peer (Agnostic) |
|---|---:|---:|---: | ---: | ---: | ---: | ---: | ---:|
| **Brain** | 89.10 / 97.20 | 86.80 / 96.90 | 84.43 / 96.22 | 84.65 / 96.21 | 84.39 / 96.22 | 85.07 / 96.29 | 85.02 / 96.21 | 84.58 / 96.19 |
| **Liver** | 60.20 / 54.20 | 65.80 / 55.30 | 62.60 / 55.09 | 60.05 / 53.20 | 62.61 / 55.10 | 64.97 / 58.28 | 61.72 / 55.55 | 65.13 / 58.38 |
| **Retina** | 84.40 / 85.60 | 81.10 / 80.90 | 85.20 / 85.92 | 84.94 / 85.51 | 85.23 / 85.98 | 84.59 / 84.65 | 84.40 / 84.49 | 84.61 / 84.68 |
