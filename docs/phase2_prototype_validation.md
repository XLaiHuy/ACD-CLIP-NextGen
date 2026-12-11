# Phase 2 CPU Prototype Validation Report (`SparseSub-ProtoCoPS-ACD-CLIP`)

All measurements below trace directly to `pytest` execution logs (`12 / 12` passed), `outputs/audit/phase2_cpu_validation.json`, `outputs/results/prop2_perturbation_curve.csv`, and `outputs/results/runs.jsonl` (`seed=0`, `num_threads=4`, `CPU_PROTOTYPE_BENCHMARK`).

---

## 1. Trainable Parameter Comparison (`13.88x` Reduction)

| Component Family | `ACD-CLIP++ (A15)` Params | `SparseSub-ProtoCoPS-ACD-CLIP` Params | Notes |
|---|---:|---:|---|
| Visual Adapters + `m_i_w` | — | `103,152` | `DWRepConvLoRA` (`r=16`) $\to$ 1 DW `5x5` at `eval()` |
| Task Projection Heads (`Seg` + `Det`) | — | `344,064` | `CLIPAnchoredLowRankHead` (`r=32`) $\to$ folded `W_eff` |
| Task LayerNorms | — | `9,216` | `6 x LayerNorm(768)` |
| Gateway Q/K + Spatial DCS | — | `509,964` | `d_a=128`, factorized `W_K` (`r_k=56`), `QuerySubspaceDCS` (`d_s=64`) |
| Prompt Learner / `Lite-ProtoCoPS` | — | `49,264` | Post-encoder `768-dim` modulator (`0` Text Encoder calls at eval) |
| Scale-Adaptive Decoder Gate | — | `2` | `gate_scale`, `gate_bias` on `3x3 || 7x7` pre-upsample logits |
| **Total Trainable** | **`14,102,031`** | **`1,015,662`** | **`13.88x` reduction** (`14.10M` vs `1.02M`) |

---

## 2. Exact FLOPs (`FlopCounterMode`) & CPU Throughput (`batch_size=4` Real `VisA` Images)

| Configuration | Trainable Params | GFLOPs (`B=1`) | GFLOPs (`B=4`) | CPU Latency (`B=4`, ms/img) | CPU FPS | Peak Py Alloc (MB) |
|---|---:|---:|---:|---:|---:|---:|
| **`ACD-CLIP++ (A15)` Single-View** (`p2_a15_single_cpu_profile_b4`) | 14,102,031 | 1,048.69 | 4,194.77 | 13,163.5 | 0.076 | 0.024 |
| **`ACD-CLIP++ (A15)` + 4-View TTA** (derived $4\times$) | 14,102,031 | 4,194.77 | 16,779.07 | 52,654.1 | 0.019 | — |
| **`SparseSub-ProtoCoPS-ACD-CLIP`** (`p2_sparsesub_protocops_cpu_profile_b4`) | **1,015,662** | **663.24** | **2,652.95** | **9,807.1** | **0.102** | **0.009** |
| **Efficiency Ratio vs `A15` Single-View** | **`13.88x`** | **`1.581x`** | **`1.581x`** | **`1.342x`** *(CPU)* | **`1.342x`** | **`2.79x`** lower |
| **Efficiency Ratio vs `A15` + 4-View TTA** | **`13.88x`** | **`6.325x`** | **`6.325x`** | **`5.369x`** *(CPU)* | **`5.369x`** | — |

> [!NOTE]
> **CPU Wall-Clock vs Compute FLOPs Gap (`1.342x` vs `1.581x`):**
> Theoretical FLOPs dropped by **`1.581x`** (passing the `>= 1.5x` compute reduction target), while single-socket laptop CPU (`i5-1130G7`) wall-clock speedup measured **`1.342x`** (`5.369x` vs 4-View TTA). On CPU, memory-bandwidth bottlenecks in Layer 1–8 (`1,370` tokens) and `nn.MultiheadAttention(..., need_weights=True)` in `ACD-CLIP-Plus/model/transformer.py` limit wall-clock scaling. Under `frozen_plan.md` Kill Criterion M3, **GPU CUDA `batch >= 4` throughput must be verified at the start of Phase 3** to confirm `>= 1.5x` wall-clock speedup on GPU hardware.

---

## 3. Automated Verification Matrix (`pytest tests -v` — `12 / 12 PASSED`)

| Verification Gate | Test File | Verified Behavior & Measured Threshold | Status |
|---|---|---|---|
| **Phase 0 Harness & Hooks** | `tests/test_harness_and_hooks.py` | `CLAUDE.md` & `AGENTS.md` `< 200` lines; `hooks/check_code.py --scan-all` exit `0`; blocks seed/split/binned/Medical-6 violations; `ACD-CLIP-Plus` snapshot unchanged (`PASS`). | **PASS (4/4)** |
| **Proposition 1 Folding Parity** | `tests/test_m1_parity.py` | `DWRepConvLoRA`, `CLIPAnchoredLowRankHead`, `FactorizedKeyProj`, and full end-to-end `SparseSub-ProtoCoPS-ACD-CLIP` on perturbed non-zero weights: max abs diff `< 1e-5` (FP32). | **PASS (3/3)** |
| **M2 Zero Text Encoder Calls & Sink Immunity** | `tests/test_m2_protocops.py` | After one-time `T_0` caching, `3` batches of image inference trigger **`0` Text Transformer calls**; `+1e4` sink corruption causes **`0.0`** prototype change. | **PASS (2/2)** |
| **Proposition 2 & Sink Zero-Leakage** | `tests/test_m3_sink_and_prop2.py` | Real `ViT-L/14` block 9 (`N_merged in {10, 100, 479, 890}` at $\epsilon_{\text{bg}}=0$): `attn L1 < 1e-6`, `output diff < 1e-5` (vs `> 0.15` naive L1 error); `+1000.0` sink corruption yields **`0.0` diff** and **`0.0` grad** in `Seg` and `Det`. | **PASS (2/2)** |
| **M4 1-Batch Backward, FamilySafe & TTA Distill** | `tests/test_m4_backward_and_familysafe.py` | Real 2-image `VisA` batch, 2 steps: `0` grads on frozen CLIP, finite grads on all trainable adapters, active family effective anchor/task ratio **`<= 0.10`**, 4-View TTA teacher $\to$ 1-View sparse student backward & eval pass. | **PASS (1/1)** |

---

## 4. Proposition 2 Empirical Perturbation Curve (`prop2_perturbation_curve.csv`)

Measured on real `CLIP ViT-L/14` `resblocks[8]` (`n_keep = 480`, varying $N_{\text{merged}} \in \{479, 890\}$ and background dispersion $\epsilon_{\text{bg}}$):

| $N_{\text{merged}}$ | $\epsilon_{\text{bg}}$ | `+log(N_merged)` Attn $L_1$ | Naive Attn $L_1$ | `+log(N_merged)` Output MAE | Naive Output MAE |
|---:|---:|---:|---:|---:|---:|
| 479 | 0.00 | `1.53e-07` | `1.017` | `1.87e-07` | `0.0988` |
| 479 | 0.10 | `3.21e-07` | `0.884` | `1.42e-07` | `0.0780` |
| 479 | 0.50 | `6.73e-06` | `0.871` | `2.91e-06` | `0.0803` |
| 890 | 0.00 | `1.82e-07` | `1.351` | `2.88e-07` | `0.1178` |
| 890 | 0.10 | `1.82e-07` | `1.203` | `1.89e-07` | `0.1126` |
| 890 | 0.50 | `7.46e-06` | `1.180` | `3.82e-06` | `0.1048` |

The empirical results directly match Proposition 2: `+log(N_merged)` preserves attention mass cleanly across $N_{\text{merged}}$, whereas naive merging collapses with $\Omega(1)$ attention error (`0.87–1.35`).
