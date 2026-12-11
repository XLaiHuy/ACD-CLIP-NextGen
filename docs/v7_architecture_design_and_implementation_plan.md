# `nextgen_acd_clip` `v7` Architecture, Loss & Training Specification and Implementation Plan

**Author:** Techlead AI Engineer (`Reviewer — AI Researcher — Techlead AI Engineer` Audit Synthesis)  
**Target Scope:** `nextgen_acd_clip` (`v7` redesign replacing `v6` and rejecting symptomatic `v6.1` patches)  
**Status:** Design Specification & Implementation Plan (Pending User Approval; **0 files in `src/` or `tests/` modified**)  
**Compliance:** 100% read-only on `src/`, `tests/`, `ACD-CLIP-Plus/`, and `data/`; zero Medical target manifest/image access; zero Medical target dataset identifiers; all math and parameter counts verified locally on CPU (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`).

---

## Executive Summary

On Cross-Industrial Dev (`VisA -> MVTec`, `outputs/stage1a/runs.jsonl:2,7`), `v6` (`A5_full`) collapsed by **`-4.91 pp` Macro Pixel AP (`40.25%` vs `45.16%`)**, **`-2.15 pp` PRO (`84.12%` vs `86.27%`)**, and **`-3.31 pp` Pooled Pixel AP (`19.70%` vs `23.01%`)** relative to `ACD-CLIP-Plus` (`A15_1View`). Cross-checking `outputs/stage1a/a5_full.npz`, `nextgen_acd_clip/src/`, and the `VisA` full-dataset EDA (`N = 2,162` images, `N_anom = 1,200` masks, `36`-image CLIP ViT-L/14@336px token sweep) establishes that `v6` failed due to four interacting representation and optimization flaws rather than minor tuning errors:

1. **Unanchored Cross-Class Cosine Offsets & Per-Image Normal Hallucinations:** Normal `MVTec` images reached `pmax_norm = 0.49–0.92` (`cable: 0.912`, `toothbrush: 0.924`, `transistor: 0.828`, `screw: 0.727`, `pill: 0.670`, `capsule: 0.585` vs `A15: 0.000–0.323`) and `det_norm = 0.070–0.990`. This stemmed from forcing Layer-8/16 patches through Layer-24-calibrated `ln_post @ W_0` with `base_gate = [0.25, 0.625, 1.0]` (`4.0x` LayerNorm drift amplification at Stage 0), constant-norm `Lat_LN(32)` before `LeakyReLU`, unregularized `StageTextAligner` drift (evaluated outside `L_kg`/`L_k`), and ungated `LiteProtoCoPS` (`lr = 5e-4`, detached `det_logit`, and `c_anom > 0.50` feedback loop).
2. **Premature Layer-12 Pruning & Heterogeneous Quadrant Merging:** Pruning 40% of tokens at Layer 12 using untrained `d_glob` cosine variance locked subtle defects out of L13–L24 self-attention; geometric `18x18` quadrants cut $\epsilon_{\text{bg}}$ by only `1.2%–5.5%` with a `16.7–19.5` Pre-LN Jensen gap; and `propagate_merged_bg_delta` injected uniform quadrant step-edges into `DWRepConvLoRA` (which itself lacked cross-channel spatial mixing due to `groups=16`).
3. **Dead Training Decoder & Normal-Image Spike Amplification:** `blur_in_train=False` froze `ScaleAdaptiveDualKernelDecoder` gate parameters (`grad = None`) across all 15 epochs, while `compute_w_fine` returned `w_fine = 0.957` (`3x3`) on normal images with small false-positive peaks instead of coarse `7x7` suppression.
4. **Weakened Background Losses & Normal-Blind TTA Distillation:** `BinaryDiceLoss(smooth=1.0)` yielded `grad = 5.55e-9` on normal images; `37x37` `HPA-DSR` excluded a `42px` ring around defects (`grad = 0.0` near boundaries) and penalized `hard_neg` against constant `0.50` with a `0.08` normal floor; 4-View TTA distillation used `spatial_gate = 0.0` on normal/background pixels; and `ZeroOriginFamilySafeAnchor` omitted the `R_med` denominator while pulling `lora_B` to `0.0` from Step 0.

**`v7-VPR` Redesign Outcome:** Replacing the symptomatic `v6` and rejected `v6.1` patches with first-principles fixes across all 4 groups produces a **`1,946,908`-parameter (`1.95M`, `7.43 MB` FP32)** architecture (base `1,946,899` + `+9` `VPRDomainGates` parameters)—**`5.12x` lighter than original `ACD-CLIP` (`N=3`: `9.96M`), `6.82x` lighter than original `ACD-CLIP` (`N=4`: `13.28M`), and `7.24x` lighter than `ACD-CLIP++` (`14.10M`)**—while preserving every scientific and systems invariant (`0` test-time Text Encoder calls, `< 1e-5` FP32 weight folding parity, `< 10 MB` checkpoint, `benchmark_exact` evaluation, and `>= 1.5x` / `>= 6x` CUDA throughput targets).

---

## 1. Design Philosophy & Architecture Decision Matrix (`v6` vs `v6.1` vs `v7`)

### 1.1 Engineering Principles Governing `v7`
1. **Fix Root Geometry, Never Patch Downstream Symptoms:** Eliminate `LayerNorm` scale-cancellation (`4x` Stage-0 drift), `Lat_LN` norm-equalization, unregularized `StageTextAligner`, `42px` loss blind spots, and `replicate`-padding boundary bias at their algebraic origin.
2. **Preserve `ACD-CLIP++` (`A15`) Strengths Without Its `14.10M` Bloat:** Retain cross-channel `3x3 + 5x5` Conv-LoRA mixing, wide task-head rank, full-resolution `518x518` normal/foreground background suppression, `5e-5` text/prompt learning rate, and consistent coarse suppression on normal maps—while keeping Prop. 1 folding (`< 1e-5`) and `< 10 MB` checkpoint size.
3. **Zero Target-Domain Leakage & Physics-Based Domain Generalization:** Remove `domain == "Medical"` decoder branching, enforce zero Medical target access/identifiers, and bridge the 5-axis Industrial $\to$ Medical domain gap (CT low soft-tissue contrast, MRI arbitrary scale & bias field, OCT coherent speckle & horizontal strata, Endoscopy specular glares & giant lesions) purely via generic architectural priors and label-preserving source physics augmentations.

### 1.2 Comprehensive Decision Matrix

| Mechanism / Component | `v6` Mechanism & Measured Failure | Proposed `v6.1` & Why Rejected | `v7` Decision & First-Principles Redesign | Comparison vs `ACD-CLIP` / `ACD-CLIP++` / Literature |
|---|---|---|---|---|
| **G1-1: Sink Discovery** | `4.5x med` + `1.8x nbr_mean` (`replicate` pad) + circular `rough_risk > 0.72` veto + `max_sinks=8`. Corner `replicate` adds 3 self-copies; `max_sinks=8` overflows at L16 (`max=12` on VisA); 2-patch pairs evade `1.8x`; `rough_risk` veto leaks real sinks when `pmax_norm=0.83–0.92`. | `nbr_3rd` + local risk veto. **Rejected:** `replicate` corner gives `nbr_3rd = self` (`ratio=1.0`, 100% blind); 1D lines jump `2.5x -> 5.0x` (false sink flags); local risk veto remains circular on uncalibrated `T_0`. | **Radically Replace (`Sink-V7`):** Zero-padded valid-count `3x3` mean (`{3,5,8}`, no self-copies) + `5x5` outer-ring 2-patch pair detector (`high_nbr_cnt3==1 & high_cnt5<=2`) + **Directional Cosine Incoherence Guard** (`mean_cos < 0.45 & max_cos < 0.65`, 0 text circularity!) + `max_sinks=24` + unified `stage_cur_sink_mask` persistence release (`>=2.5x`). | Original `ACD-CLIP` & `A15`: no sink isolation (sinks leak into Conv-LoRA & GAP). Darcet et al. (2024) require retraining registers from scratch. `Sink-V7` uses VisA EDA separation (`sink cos=0.12` vs `tiny defect cos=0.51`) with 0 params & 0 text circularity. |
| **G1-2: Sparse-ViT Pruning & BG Merging** | Prune at `(12, 16)` `keep=(0.60, 0.35)` via untrained L12 `d_glob`, `n_bg_clusters=4` geometric quadrants pre-`ln_1` (`1.98x` Jensen gap, `-1.2%..5.5%` $\epsilon_{\text{bg}}$), uniform $\Delta_q$ broadcast into L16/L24 `DWRepConvLoRA`. Locks subtle defects out of L13–L24. | Minor tweaks. **Modified:** L12 blind pruning + geometric quadrants fail on centered/layered medical anatomy and large objects. | **Radically Replace (`Late-Tier Spherical-Cluster Sparse-ViT`):** Keep **Blocks 1–16 100% dense** (BF16 FlashAttention2; Stage-0 `L8` and Stage-1 `L16` see full uncorrupted grids); prune at **`(16, 20)` with `keep=(0.55, 0.35)`** guided by `0.5*d_glob + 0.5*stage1_risk` (`3x3` dilate + `6x6` grid); replace quadrants with **3-iter spherical K-means (`M=4`)** (`-83.3%` intra-cluster variance, preserves exact `<1e-6` Prop. 2 `+log N` at $\epsilon_{\text{bg}}=0$). | `ACD-CLIP` / `A15`: dense `1,369` tokens across all 24 blocks. `ToMe` (ICLR 2023) & `KeepAD` (2026) drop tokens permanently or train extra `W_q, W_k`. `v7` delays pruning past L16 Stage-1 adaptation and cuts BG dispersion before `ln_1`. |
| **G1-3: Scale-Adaptive Dual-Kernel Decoder** | `blur_in_train=False` freezes `gate_raw_scale/bias` (`grad=None`); `a_hat < 0.03` yields `w_fine=0.957` (`3x3`) on normal images with small FP clusters; `domain=="Medical"` switches `(7,1.0)->(9,1.5)`. | Keep eval-only MAD gate. **Rejected:** dead gradients + train/eval logit gap + normal-image spike amplification. | **Radically Replace (`CalibratedDualKernelDecoderV7`):** **`blur_in_train=True`** (train/eval kernel parity, live grads); 3-kernel continuous basis `(3x3@0.6, 7x7@1.0, 9x9@1.35)` **with zero `domain` string branching**; dual-gated `w_fine = w_area * g_conf` where `g_conf = sigmoid(softplus(s)*m_peak + b)` suppresses `w_fine -> 0.002` on normal/weak-FP maps while preserving `w_fine = 0.84` on sharp 1% lesions and `w_fine = 0.06` on 21% broad lesions. | `ACD-CLIP` (`9x9@1.5` blurs out `<1%` VisA/CT lesions); `A15` (`7x7@1.0` Ind / `9x9@1.5` Med, hard domain switch). `v7` unifies sharp focal CT/VisA rescue and broad OCT/Endoscopy/normal smoothing in one differentiable, domain-tag-free module. |
| **G2-1: Visual Spatial Adapter** | `DWRepConvLoRA` (`r=16`, `groups=16` depthwise `3x3 + 5x5 + id -> SiLU`), `AddWeight(change_x=False)`. Zero cross-channel spatial mixing (`groups=16`). | Keep depthwise. **Modified:** lack of cross-channel `3x3/5x5` interaction weakens texture-defect decoupling (`cable`, `metal_nut`, `grid`). | **Refine & Upgrade (`RepConvLoRAV7`):** Full cross-channel `groups=1` `conv_3x3` + `conv_5x5` + `id_scale` inside rank `r=24` bottleneck (`68.8k/stage`, `206.4k` total), folded linearly at `.eval()` into **one `Conv2d(24,24,5x5)`** (`diff = 8.2e-8 < 1e-5`); restore `AddWeight(change_x=True)` matching `A15`. | `A15` `ConvLoraAdapter` (`6.51M` due to `1x1` `2048->1024` `fusion_conv`); `RepVGG` (Ding et al. 2021). `v7` gets full cross-channel `3x3+5x5` mixing at `31.6x` fewer params than `A15` with exact RepVGG folding. |
| **G2-2: Task Projection Heads (`W_0`, `Lat_LN`, Rank)** | `CLIPAnchoredLowRankHead` (`r=32`, `Lat_LN(32) -> LeakyReLU`, `base_gate=[0.25, 0.625, 1.0]`, frozen `ln_post`). Breaks Prop. 1 folding (`effective_weight` drops `A,B`), `Lat_LN` forces constant norm on normal patches, `base_gate=0.25` causes `4x` drift amplification inside `LN(768)`, `ln_post` mismatches L8/L16. | `SwiGLU` bottleneck + `W_0` decay. **Rejected:** `SwiGLU` stays rank-32 & unfoldable (`+197k` params); `W_0` decay `g->0` is algebraically identical to `Delta / g` amplification (`diff=2.6e-4`) and breaks CLIP Zero-Origin anchor. | **Radically Replace (`DualCLIPAnchoredWideHeadsV7`):** Per-stage `StageLN(1024)` (init from `ln_post`) + fixed `1.0 * W_0` (**no `base_gate` cancellation!**) + **foldable linear residual `r_lin=32`** (`W_eff = W_0 + scale_lin * A_lin @ B_lin` single matmul at `.eval()`) + **zero-init nonlinear residual `r_nl=64` WITHOUT `Lat_LN`** (`bias_A_nl` + `LeakyReLU(0.1)` + folded `B_nl*scale_nl`), `diff = 3.1e-6 < 1e-5`. | `A15` `MLPAdapter(1024->256->768)` (`2.77M`, no `W_0` anchor); `AA-CLIP` (CVPR 2025) linear residual anchors. `v7` gives rank-96 capacity (`3x` `v6`) + true Zero-Origin `W_0` preservation at `1.05M` (`2.6x` smaller than `A15`). |
| **G2-3: Text Stream & Gateway** | `L4/L8` text passed through `L12`-calibrated `ln_final @ text_proj`; `StageTextAligner` (`r=16`) sits **outside** `L_kg/L_k`; `attn_dim=112, scan_dim=48, key_rank=48`; `q_clean` zeros sinks before `cumsum`. | Keep as-is. **Modified:** unregularized `StageTextAligner` at `1e-3` LR memorizes `VisA` classes. | **Refine (`StageTextAlignerV7` + `CompactAttentionGatewayV7`):** Keep `t0_mode="clip_proj"` (aligned with `W_0` at Step 0) + `StageTextAligner` (`r=16`) **regularized against `t0_raw.detach()` via `L_kg`/`L_k`** at `5e-5` LR; bump gateway to `(attn_dim=128, scan_dim=64, key_rank=64)`, keep `Shared-Simplex` (zero noun leakage), and `3x3`-inpaint sinks in `q_patch` before `4-dir` scan. | `A15` uses `TextLoraAdapter` + `768`-D `DFGSS2D` (`4.73M`) + independent `w_n, w_a`. `v7` keeps 0 test-time Text Encoder calls, strict `Shared-Simplex` noun invariance, and anchors `StageTextAligner` to frozen CLIP `t0_raw`. |
| **G3: Test-Time Prompt Adaptation (`0` Text Calls)** | `LiteProtoCoPS` (`lr=5e-4`): ungated `delta_norm` shifts `T_norm(I)` on normal scans; raw `c_anom = (conf-0.5)/0.3` fires on shifted normal maps; `main_text.detach()` starves `loss_det`; `p=16` unconstrained `out_proj`. | `Focal-MAD` + Orthogonal Projection $\perp d_0$. **Rejected:** `Focal-MAD` gives `z=26.3` on bimodal normal `cable` vs `z=6.86` on 35% defect; $\perp d_0$ shrinks $\|T'\cdot d_0\|$ and tilts hyperplane into uncalibrated 766-D subspace. | **Radically Replace (`SafeProtoCoPSV7`):** (1) **Dual-Condition Anomaly Gate** requiring BOTH `p_top5 > 0.65` AND Stage-1 contrast gap `gap_1 = cos(p_a, d_0) - cos(p_n, d_0) > 0.15`; (2) **Symmetric Common-Mode Carrier + Tanh-Bounded Norm** (`||delta_norm|| <= 0.08`, `||delta_anom|| <= 0.25`); (3) **Remove `.detach()` on `main_text` in `det_logit`**; (4) `lr = 5e-5` (`10x` reduction, matching `A15`). | `A15` uses stationary class-level `SoftPromptLearner` (`lr=5e-5`, `L_kg=0.01`, `L_k=0.002`). `CoPS` (CVPR 2026) re-runs Text Transformer per image. `SafeProtoCoPSV7` achieves conditional test-time adaptation (`0` Text calls) without normal-image drift. |
| **G4-1: Seg & Background Losses** | `BinaryDiceLoss(smooth=1.0)` on normal images (`grad=5.55e-9`); `37x37` `HPA-DSR` excludes `42px` boundary ring (`grad=0`), anchors `l_neg` to `0.50`, stops normal suppression at `floor=0.08`. | Focal Tail Loss + Intra-Image Relative Margin. **Rejected:** focal tail loss overfits VisA textures (`ECE=0.264`) without fixing cross-class offsets; intra-image margin is undefined on normal images (`44.5%` of VisA), shift-invariant (breaks dataset Pixel AP), and keeps `42px` ring blind spot. | **Radically Replace (`PosOnlyDice` + `Full-Res 518x518 HPA-DSR-V7`):** Compute `BinaryDiceLoss` only on anomalous images (`mask.sum()>0`); run `HPA-DSR-V7` at **`518x518`** (no `42px` ring!): on normal images minimize `topk_5%(p_anom).mean() + 0.25*pmax` **to `0.0`** (`grad=7.5e-5`, `13,400x` stronger than `v6` Dice); on anomalous images minimize `ReLU(hard_bg - hard_fg.mean() + 0.05).mean()` (`lambda_hpa = 0.25`). | Directly restores `A15`'s `518x518` `hard_background_patch_ranking_loss` (`utils.py:417-464`) + `pmax` normal tail pressure, eliminating `v6`'s `37x37` `42px` blind spot, fixed `0.50` anchor, and `0.08` floor. |
| **G4-2: 4-View TTA Distill, Anchor, Optim & Augment** | `spatial_gate=0.0` on normal/BG pixels; unblurred teacher (`blur_in_train=False`); unnormalized `anchor_lambda` pulls `lora_B -> 0` at Step 0; `ColorJitter(0.5)` only (no grayscale/bias/speckle/gamma). | Keep `v6` distillation & augmentations. **Modified:** sparse student receives 0 dense-teacher feedback on pruned BG; `VisA` bright/sharp-edge bias hurts medical transfer. | **Refine & Upgrade:** `blur_in_train=True` (teacher-student parity) + **`spatial_gate = 0.25 + 0.75*(mask + boundary)`** (distills dense BG stability); normalize family anchor gradient by `sqrt(N_fam)` + optional `E1` structural origin snapshot (`anchor_lambda = 0.05` normalized, `rho=0.10`); add **generic medical-physics source augmentations** (`RandomGrayscale`, smooth bias field, gamma/contrast compression, mild multiplicative speckle). | `A15` runs `4x` TTA at eval and anchors to converged `E1` normalized by `R_med=23.11`. `v7` distills 4-view dense TTA (with BG coverage) into a 1-view sparse student and bridges RGB/high-SNR `VisA` to low-SNR/achromatic modalities without target access. |

---

## 2. Exact Mathematical Specification (`v7`)

Throughout this specification, let batch size be $B$, input resolution $H_{\text{img}} = W_{\text{img}} = 518$, ViT patch grid $H = W = 37$ ($N = H \cdot W = 1369$ patches, `14x14 px` patch stride), stage count $G = 3$ (Visual layers $\{8, 16, 24\}$, Text layers $\{4, 8, 12\}$), $D_v = 1024$, and $D_t = 768$.

### 2.1 Group 1: Sink Discovery, Late-Tier Sparse-ViT & Calibrated Dual-Kernel Decoder

#### 2.1.1 Zero-Circularity Spatial-Valid & Cosine-Coherence Sink Isolation (`Sink-V7`)
Given patch tokens $X \in \mathbb{R}^{B \times N \times D_v}$ (`detach().float()`), let $n_i = \|X_i\|_2$, $\mu_{\text{med}} = \max(\operatorname{median}_j(n_j), 10^{-6})$, and reshape $n$ onto $H \times W$ as $N_{2\text{D}} \in \mathbb{R}^{B \times 1 \times H \times W}$.

1. **Zero-Padded Valid-Count `3x3` Neighbor Mean (Fixes Corner/Edge `replicate` Bias):**
   Let $K_3 = \mathbf{1}_{1\times 1\times 3\times 3}$ and $M_{\text{ones}} = \mathbf{1}_{B\times 1\times H\times W}$. With zero padding (`padding=1`):
   $$\text{cnt}_3 = \operatorname{Conv2d}(M_{\text{ones}}, K_3, \text{pad}=1) - 1, \qquad \bar{n}_{\mathcal{N}_8^{\text{valid}}(i)} = \frac{(\operatorname{Conv2d}(N_{2\text{D}}, K_3, \text{pad}=1) - N_{2\text{D}})_i}{\max(\text{cnt}_{3,i}, 1)}.$$
   At corners, $\text{cnt}_3 = 3$; at edges, $\text{cnt}_3 = 5$; at interior, $\text{cnt}_3 = 8$. Zero self-copies enter $\bar{n}_{\mathcal{N}_8^{\text{valid}}}$.

2. **1-Patch & 2-Patch Adjacent Sink Isolation (Rejects $\ge 3$-Patch 1D Wires & Blobs):**
   Let $H_{\text{raw}} = \mathbb{I}[n_i \ge \tau_{\text{norm}} \mu_{\text{med}}]$ with $\tau_{\text{norm}} = 4.5$. Compute `3x3` high-neighbor count $c^{(3)}_i = (\operatorname{Conv2d}(H_{\text{raw}}, K_3, 1) - H_{\text{raw}})_i$, `5x5` high total $c^{(5)}_i = \operatorname{Conv2d}(H_{\text{raw}}, K_5, 2)_i$, and `5x5` non-high background mean:
   $$\bar{n}_{\text{bg},5}(i) = \frac{\operatorname{Conv2d}(N_{2\text{D}} \odot (1 - H_{\text{raw}}), K_5, 2)_i}{\max(\operatorname{Conv2d}(1 - H_{\text{raw}}, K_5, 2)_i, 1)}.$$
   With $\tau_{\text{nbr}} = 1.8$:
   $$\text{isolated}_i = \Big(c^{(3)}_i = 0 \;\wedge\; n_i \ge \tau_{\text{nbr}} \bar{n}_{\mathcal{N}_8^{\text{valid}}(i)}\Big) \;\vee\; \Big(c^{(3)}_i = 1 \;\wedge\; c^{(5)}_i \le 2 \;\wedge\; n_i \ge \tau_{\text{nbr}} \bar{n}_{\text{bg},5}(i)\Big).$$

3. **Directional Cosine Incoherence Guard (Replaces Circular `rough_risk` Veto):**
   Let $u_i = X_i / \max(n_i, 10^{-6})$. Over the 8 valid offsets $(\Delta y, \Delta x) \in \{-1, 0, 1\}^2 \setminus \{(0,0)\}$ (ignoring zero-padded out-of-bounds slots):
   $$\bar{c}_i = \frac{1}{\text{cnt}_{3,i}} \sum_{j \in \mathcal{N}_8^{\text{valid}}(i)} \langle u_i, u_j \rangle, \qquad c^{\max}_i = \max_{j \in \mathcal{N}_8^{\text{valid}}(i)} \langle u_i, u_j \rangle.$$
   $$\text{incoherent}_i = \big(\bar{c}_i < 0.45 \;\wedge\; c^{\max}_i < 0.65\big) \;\vee\; \big(n_i \ge 10.0\,\mu_{\text{med}}\big).$$
   Eligible sinks are `eligible = raw_high & isolated & incoherent`, capped at **`max_sinks = 24`** (eliminating Layer-16 overflow up to `12` on `VisA` and margin-induced spikes on CT/MRI/OCT).

4. **Consistent Persistence Tracking (Fixes `cum_sink_mask` Desync):**
   At layer $\ell \in \{8, 16, 20, 24\}$, persistence from previous checkpoint $\ell_{\text{prev}}$ is:
   $$S_{\text{persist}}^{(\ell)} = S^{(\ell_{\text{prev}})} \;\wedge\; \big(n^{(\ell)} \ge 2.5\,\mu_{\text{med}}^{(\ell)}\big) \;\wedge\; \text{isolated}^{(\ell)} \;\wedge\; \text{incoherent}^{(\ell)}, \qquad S_{\text{cur}}^{(\ell)} = S_{\text{raw}}^{(\ell)} \;\vee\; S_{\text{persist}}^{(\ell)}.$$
   Every downstream consumer (`Pre-Conv Sink Shield`, `vit_grid`, `seg_clean`, `det_pool`, `select_keep_indices`, `extract_stage1_prototypes`) uses the exact same **$S_{\text{cur}}^{(\ell)}$**—tokens whose norm drops below `2.5 * med` are cleanly released rather than permanently frozen.

*Failure Modes & Edge Cases:*
- *3-patch contiguous register cluster:* Would have $c^{(5)}_i = 3 > 2$ and evade `isolated_2pair`; if $n_i \ge 10\,\mu_{\text{med}}$, `incoherent` still bypasses cosine guard only if $c^{(3)}_i \le 1$. Mitigated because VisA EDA (`N=832` sinks) showed `0` blobs $\ge 3$ patches, and keeping $\ge 3$-patch high-norm coherent structures protects tiny real lesions and 1D edges.
- *High-contrast 1-patch Endoscopy specular glare:* Has high local feature coherence ($c^{\max}_i \ge 0.65$ or $\bar{c}_i \ge 0.45$) and moderate norm ($< 10\,\mu_{\text{med}}$), so it is **not** falsely inpainted as a ViT register.

#### 2.1.2 Late-Tier Spherical-Cluster Sparse-ViT (`pruning_layers=(16, 20)`, `keep=(0.55, 0.35)`)
1. **Dense Blocks 1–16 (Native BF16 FlashAttention2):**
   Blocks 1–16 run on all $1 + 1369 = 1370$ tokens with `attn_mask=None`, using native BF16 `F.scaled_dot_product_attention`. Both Stage 0 (`L8`) and Stage 1 (`L16`) `RepConvLoRAV7` + `task_heads` + `Stage1 Prototypes` receive **100% uncorrupted dense patch grids**.
2. **Risk-Informed Two-Tier Pruning at Layers 16 & 20:**
   - At **Layer 16** (Tier 1, `keep_ratio = 0.55`, $K_1 = 753$ kept patches): priority combines `0.5 * d_glob_16 + 0.5 * stage1_risk.detach()`, smoothed via `3x3` max-pool + `6x6` spatial coverage anchors (`stride=6, bonus=0.25`).
   - At **Layer 20** (Tier 2, `keep_ratio = 0.35`, $K_2 = 479$ kept patches, restricted to Tier-1 kept mask): priority combines `0.5 * d_glob_20 + 0.5 * stage1_risk.detach()` (or refreshed L20 projection risk).
3. **Spherical K-Means (`M = 4`) Background Clustering + FP32 `+log N_m` Attention:**
   Given pruned non-sink tokens $P = \{i : \neg \text{keep}_i \wedge \neg S_{\text{cur},i}\}$ and unit vectors $u_i = X_i / \max(\|X_i\|_2, 10^{-6})$ (`detach().float()`):
   - Initialize $M = 4$ centroids deterministically via 4 norm-quartile tokens in $P$ (or farthest-point greedy over $u_i$ starting from the token closest to $\bar{u}_P$, deterministic with zero RNG!).
   - Run 3 iterations of cosine assignment $m(i) = \arg\max_{m \in \{1..4\}} \langle u_i, \mu_m \rangle$ and unit centroid update $\mu_m \leftarrow \operatorname{normalize}(\sum_{m(i)=m} u_i)$.
   - Average unnormalized tokens within each cluster $m$: $\bar{b}_m = \frac{1}{N_m} \sum_{m(i)=m} X_i$ (masking empty clusters with `-1e9` in attention logits).
   - Execute Blocks 17–24 with FP32 SDPA (`forward_resblock_fp32_attn`) and additive bias $+\ln(N_m)$ on merged-BG key columns.
   - **Carry-Forward Update:** At L20 and L24, scatter kept tokens into `carry_grid` and apply `propagate_merged_bg_delta` cleanly across each cluster $m$ **before** `RepConvLoRAV7[2]` (with L24 `RepConvLoRAV7` operating smoothly because Blocks 17–24 spherical clustering reduces intra-cluster $\epsilon_{\text{bg}}$ variance by **`83.3%`** vs geometric quadrants).

*Failure Modes & Edge Cases:*
- *Degenerate uniform background ($\epsilon_{\text{bg}} = 0$):* All background tokens collapse into identical cluster(s) with exact token counts summing to $N_{\text{pruned}}$; Prop. 2 `+log N_m` error remains `< 1e-6` (`test_m3_sink_and_prop2.py`).
- *Empty cluster ($N_m = 0$):* Handled by `torch.where(c > 0, log(c), -1e9)` in `build_proportional_attn_mask_batched`, preventing `log(0) = -inf` NaN gradients.

#### 2.1.3 Train-Active, Domain-Tag-Free `CalibratedDualKernelDecoderV7`
Remove `domain` branching and set **`blur_in_train = True`** unconditionally. Let $\bar{L} = \frac{1}{G}\sum_{s=1}^G L_s \in \mathbb{R}^{B \times 2 \times 37 \times 37}$, margin $m = \bar{L}_{:,1} - \bar{L}_{:,0}$, and impulse-damped local margin:
$$m_{\text{loc}} = 0.5\,m + 0.5\,\operatorname{AvgPool}_{3\times 3}^{\text{valid}}(m).$$
1. **Effective Area Concentration $w_{\text{area}}$:**
   Compute $\text{med} = \operatorname{median}(m_{\text{loc}})$, $\text{mad} = 1.4826\,\operatorname{median}(|m_{\text{loc}} - \text{med}|)$, $\tau = \text{med} + 2.5\,\text{mad}$, $q = \operatorname{ReLU}(m_{\text{loc}} - \tau)$, and:
   $$\hat{a} = \begin{cases} \dfrac{(\sum q)^2}{N \sum q^2} & \text{if } \max(q) > 10^{-7}, \\ 0.50 & \text{otherwise}, \end{cases} \qquad z_{\text{area}} = \operatorname{clamp}\big(\operatorname{logit}(\hat{a}) - \operatorname{logit}(0.03), -8, 8\big).\text{detach}()$$
   $$w_{\text{area}} = \sigma\big(-\operatorname{softplus}(\theta_s) \cdot z_{\text{area}} + \theta_b\big).$$
2. **Scale-Invariant Peak-SNR Confidence Gate $g_{\text{conf}}$ (Fixes Normal-Image `w_fine -> 1.0` Spike Amplification & Preserves `1x==10x` Amplitude Invariance):**
   $$\Delta_{\text{peak}} = \max(m_{\text{loc}}) - \text{med}, \qquad \text{snr}_{\text{peak}} = \operatorname{clamp}\left(\frac{\Delta_{\text{peak}}}{\max(\text{mad},\, 0.05\,\Delta_{\text{peak}} + 10^{-6})},\, 0,\, 25\right),$$
   $$g_{\text{conf}} = \sigma\big(\operatorname{softplus}(\phi_s) \cdot (\text{snr}_{\text{peak}} - 4.8) + \phi_b\big), \qquad w_{\text{fine}} = w_{\text{area}} \cdot g_{\text{conf}},$$
   initialized at $(\theta_s, \theta_b, \phi_s, \phi_b) = (1.0, 0.0, 1.5, 0.0)$.
3. **Continuous 3-Basis Multi-Scale Kernel Mixture (No `domain == "Medical"` Flag):**
   $$w_{\text{coarse}} = (1 - w_{\text{fine}}) \cdot \sigma\big(\operatorname{logit}(\hat{a}) - \operatorname{logit}(0.10)\big), \qquad w_{\text{mid}} = 1 - w_{\text{fine}} - w_{\text{coarse}},$$
   $$\tilde{L} = w_{\text{fine}}\,G_{3\times 3, \sigma=0.6}(\bar{L}) + w_{\text{mid}}\,G_{7\times 7, \sigma=1.0}(\bar{L}) + w_{\text{coarse}}\,G_{9\times 9, \sigma=1.35}(\bar{L}).$$
   Upsample $\tilde{L}$ bilinearly (`align_corners=True`) to `518x518` and apply `F.softmax(..., dim=1)`.
   - *Verified Behavior:* Normal map with weak `2x2` FP cluster gives `w_fine = 0.0018` (heavy smoothing); sharp `1%` lesion gives `w_fine = 0.8411` (`3x3` preservation); broad `21%` lesion gives `w_fine = 0.0564` (smooth regional coherence); all 4 gate parameters receive non-zero training gradients.

---

### 2.2 Group 2: Visual/Text Representation & Anchor Geometry

#### 2.2.1 `RepConvLoRAV7` (Full Cross-Channel Spatial Mixing + Prop. 1 Folding)
For each stage $s \in \{0, 1, 2\}$ ($L \in \{8, 16, 24\}$), project $x \in \mathbb{R}^{N \times B \times 1024}$ to bottleneck rank $r_c = 24$:
$$Z = (x A_s) \in \mathbb{R}^{B \times 24 \times H \times W}, \qquad M(Z) = \begin{cases} \operatorname{Conv}_{3\times 3}(Z) + \operatorname{Conv}_{5\times 5}(Z) + \gamma_{\text{id},s} \odot Z & \text{(train)} \\ \operatorname{Conv}_{5\times 5}^{\text{eff}}(Z; W_{\text{eff},s}, b_{\text{eff},s}) & \text{(eval folded)} \end{cases}$$
where $\operatorname{Conv}_{3\times 3}$ and $\operatorname{Conv}_{5\times 5}$ are **full cross-channel convolutions (`groups=1`)**, and at `.eval()`:
$$W_{\text{eff},s} = \operatorname{Pad}_{1}(W_{3\times 3, s}) + W_{5\times 5, s} + \operatorname{diag}_{c}(\gamma_{\text{id},s,c}) \cdot \delta_{\Delta y=0, \Delta x=0}, \qquad b_{\text{eff},s} = b_{3\times 3,s} + b_{5\times 5,s}.$$
Then $y = \operatorname{SiLU}(M(Z)) B_s \cdot \frac{\alpha_c}{\sqrt{r_c}}$ ($\alpha_c = 2.0$, $B_s = 0$ at init), norm-stabilized and blended via `AddWeight(change_x=True, init=0.20)`:
$$\tilde{y} = y \cdot \frac{\|x\|_2}{\sqrt{\|y\|_2^2 + 1.0}}, \qquad x_{\text{out}} = (1 - i_{w,s}) \odot x + i_{w,s} \odot \tilde{y}.$$
*Verified FP32 folding max abs diff:* **`8.196e-08 < 1e-5`**.

#### 2.2.2 `DualCLIPAnchoredWideHeadsV7` (Rank-96, No `base_gate` Cancellation, No `Lat_LN`)
For each stage $s \in \{0, 1, 2\}$ and task $\text{task} \in \{\text{seg}, \text{det}\}$:
$$h_s = \operatorname{StageLN}_{\text{task}, s}(x_s), \qquad (\text{initialized identically to frozen CLIP } \text{ln\_post})$$
$$y_s = \underbrace{h_s \Big(W_0 + \frac{\alpha_{\text{lin}}}{r_{\text{lin}}} A_{\text{lin},s} B_{\text{lin},s}\Big)}_{\text{Single-Matmul Foldable Linear CLIP Anchor } (r_{\text{lin}}=32)} + \underbrace{\operatorname{LeakyReLU}_{0.1}\big(h_s A_{\text{nl},s} + b_{A,\text{nl},s}\big) \Big(\frac{\alpha_{\text{nl}}}{r_{\text{nl}}} B_{\text{nl},s}\Big)}_{\text{Zero-Init Wide Nonlinear Residual } (r_{\text{nl}}=64,\; \text{NO Lat\_LN})}$$
with $\alpha_{\text{lin}} = r_{\text{lin}} = 32$, $\alpha_{\text{nl}} = r_{\text{nl}} = 64$, $B_{\text{lin},s} = 0$, $B_{\text{nl},s} = 0$, $b_{A,\text{nl},s} = 0$ at init. Followed by $\operatorname{LN}_{768}$ and `F.normalize` (`seg`) or sink-excluded un-renormalized GAP (`det`, `det_logit_scale = 3.0`).
- **Why every `v6` Group-2 bug is eliminated:**
  1. `base_gate` is fixed at `1.0`—eliminating `LN(g * W_0 + Delta) == LN(W_0 + Delta/g)` `4.0x` Stage-0 drift amplification.
  2. `Lat_LN` is removed—normal patches with negative/near-zero pre-activations are damped cleanly (`0.1` LeakyReLU slope) instead of forced to constant norm $\sqrt{r}$.
  3. `StageLN` adapts L8/L16 activation scale before `W_0`, and `A_lin @ B_lin` (`r=32`) folds into $W_{\text{eff},s} \in \mathbb{R}^{1024 \times 768}$ at `.eval()` alongside folded $B_{\text{nl,eff},s} = \frac{\alpha_{\text{nl}}}{r_{\text{nl}}} B_{\text{nl},s}$.
  4. *Verified FP32 folding max abs diff:* **`3.099e-06 < 1e-5`**; *Step-0 diff vs frozen CLIP `ln_post @ W_0`:* **`< 1e-6`**.

#### 2.2.3 Regularized `StageTextAlignerV7` & `CompactAttentionGatewayV7`
1. **Text Anchoring Fix (Closes Unregularized `StageTextAligner` Drift):**
   `t0_raw` ($\in \mathbb{R}^{G \times 768 \times 2}$, cached once per class via `clip_proj`, `0` test-time Text Encoder calls) passes through `StageTextAlignerV7` (`LN_768 -> Linear(768,16) -> LeakyReLU(0.1) -> Linear(16,768)` residual, `lr = 5e-5`) to produce `t0_aligned`. Crucially, **`L_kg` and `L_k` are computed against `t0_raw.detach()`**, NOT `t0_aligned`:
   $$\mathcal{L}_{kg} = \frac{1}{2}\big(1 - \cos(t_{\text{aligned}}, t_{0,\text{raw}})\big) + \frac{1}{2}\big(1 - \cos(T_{\text{synth}}, t_{0,\text{raw}})\big).$$
   Thus `StageTextAlignerV7` can adapt L4/L8 projection bias while remaining strictly anchored to CLIP's frozen open-vocabulary text geometry.
2. **`CompactAttentionGatewayV7` (`attn_dim=128, scan_dim=64, key_rank=64`):**
   - Inpaint sink positions in `q_patch` via `inpaint_sink_tokens_3x3(q_patch, stage_sink, renormalize=False)` **before** `QuerySubspaceDCS`'s `FourDirectionCumulativeScan` (fixing `0.0`-dilution along scan rays).
   - Keep `Shared-Simplex` routing ($w_{\text{stage}} = \frac{1}{2}(w_n + w_a)$) so cross-stage class-noun projection leakage remains strictly `0.0`.
   - `FactorizedKeyProj(768 -> 64 -> 128)` folds into a single `(128, 768)` linear weight at `.eval()`.

---

### 2.3 Group 3: `SafeProtoCoPSV7` (`0` Test-Time Text Encoder Calls)

Given sink-free Stage-1 (`L16`) `normal_proto` $p_n \in \mathbb{R}^{B \times 768}$, `abnormal_proto` $p_a \in \mathbb{R}^{B \times 768}$, and Stage-1 probabilities $p_{\text{anom}}^{(1)} = \operatorname{softmax}(10\,\tilde{z}_1^\top t_{\text{aligned}, -1})[..., 1]$:

1. **Dual-Condition Anomaly Gate (Fixes Global-Offset & Bimodal Normal Triggers):**
   Let $p_{\text{top5}} = \operatorname{mean}_{\text{top-5\%}}(p_{\text{anom}}^{(1)})$ (computed over non-sink tokens) and let the Stage-1 cosine contrast gap along the class discrimination axis $d_0 = \operatorname{normalize}(t_{\text{aligned}, -1, 1} - t_{\text{aligned}, -1, 0})$ be:
   $$\text{gap}_1 = \langle p_a, d_0 \rangle - \langle p_n, d_0 \rangle.$$
   The anomaly modulation gate is the product of two smooth one-sided gates:
   $$c_{\text{abs}} = \operatorname{clamp}\!\left(\frac{p_{\text{top5}} - 0.65}{0.25},\, 0,\, 1\right), \qquad c_{\text{gap}} = \operatorname{clamp}\!\left(\frac{\text{gap}_1 - 0.15}{0.20},\, 0,\, 1\right), \qquad c_{\text{anom}} = c_{\text{abs}} \cdot c_{\text{gap}}.$$
   - On domain-shifted normal images (where $p_{\text{top5}}$ rises uniformly or $p_a$ does not align closer to $d_0$ than $p_n$), $c_{\text{gap}} \approx 0 \implies c_{\text{anom}} = 0$.

2. **Norm-Bounded Normal Alignment + Active `loss_det` Gradient (`lr = 5e-5`):**
   With latent dim $p = 24$, compute `delta_raw = out_proj(SiLU(h_grid))` (`[B, G, 2, 768]`). Bound both states smoothly via `tanh`-norm capping:
   $$\Delta_{\text{norm}} = \delta_{\text{norm}} \cdot \frac{\delta_{\max, n} \tanh(\|\delta_{\text{norm}}\|_2 / \delta_{\max, n})}{\max(\|\delta_{\text{norm}}\|_2, 10^{-6})}, \qquad \delta_{\max, n} = 0.08,$$
   $$\Delta_{\text{anom}} = c_{\text{anom}} \cdot \delta_{\text{anom}} \cdot \frac{\delta_{\max, a} \tanh(\|\delta_{\text{anom}}\|_2 / \delta_{\max, a})}{\max(\|\delta_{\text{anom}}\|_2, 10^{-6})}, \qquad \delta_{\max, a} = 0.25.$$
   Blend $T_{\text{synth}} = \operatorname{normalize}(t_{\text{aligned}} + \Delta)$ and $T_{\text{main}} = \operatorname{normalize}((1 - \alpha) t_{\text{aligned}} + \alpha T_{\text{synth}})$ with $\alpha_{\max} = 0.20$ (`freeze_epochs = 3`).
   - **Remove `.detach()` on `main_text[s_idx]` in `det_logit`** (`src/model.py:909`) so `loss_det` directly supervises `SafeProtoCoPSV7` to maintain normal vs abnormal image separability!
   - **Train at `protocops_lr = 5e-5`** (matching `A15` `soft_prompt_lr`, `10x` lower than `v6`).

*Failure Modes & Edge Cases:*
- *Extremely faint low-contrast CT lesion where Stage-1 `p_top5 < 0.65`:* `c_anom` gracefully stays `0.0`, falling back to the strong rank-96 `DualCLIPAnchoredWideHeadsV7` + calibrated `t_aligned` hyperplane (never hurting normal scans).
- *Shuffled-delta control (`M2`):* Shuffling $(\Delta, c_{\text{anom}})$ across a mixed normal+abnormal batch corrupts anomalous prototypes and leaks positive $\Delta_{\text{anom}}$ onto normal scans, ensuring clean separation on Dev `M2`.

---

### 2.4 Group 4: Training Objectives, 4-View TTA Distillation, Optimization & Medical-Transfer Source Augmentations

1. **Segmentation Loss (`BinaryFocalLoss` + `PosOnlyBinaryDiceLoss` + `518x518 HPA-DSR-V7`):**
   - `BinaryFocalLoss(gamma=2.0, smooth=1e-5)` over all images.
   - `PosOnlyBinaryDiceLoss(smooth=1.0)` computed **strictly on images with `mask.sum() > 0`** (eliminating the `5.55e-9` dead Dice gradient on normal images).
   - **Full-Resolution `518x518` `HPA-DSR-V7` (`lambda_hpa = 0.25`):** Operating directly on `seg_out[:, 1]` (`[B, 518, 518]`, **zero `37x37` `42px` boundary exclusion ring**, **zero `0.08` normal floor**, **zero fixed `0.50` base**):
     - *Normal images (`mask.sum() == 0`):*
       $$\mathcal{L}_{\text{HPA-norm}} = \operatorname{mean}\!\big(\operatorname{topk}_{5\%}(p_{\text{anom}})\big) + 0.25 \cdot \max(p_{\text{anom}}).$$
       Verified normal peak gradient: **`7.453e-05`** (`13,400x` stronger than `v6` Dice).
     - *Anomalous images (`mask.sum() > 0`):* Let `hard_bg = topk_5%(p_anom[~fg])` and `hard_fg = topk_5%(p_anom[fg])`:
       $$\mathcal{L}_{\text{HPA-anom}} = \operatorname{mean}\!\big(\operatorname{ReLU}(\text{hard\_bg} - \operatorname{mean}(\text{hard\_fg}) + 0.05)\big).$$
     - Combined with `Focal` + `PosOnlyDice`, normal images anchor background globally toward `0.0` while anomalous images enforce dataset-calibrated FG-above-BG margin near every lesion border.

2. **4-View TTA Distillation (`lambda_tta = 0.25`, `tta_start_epoch = 11`):**
   - Both 4-view dense teacher (`force_dense=True`) and 1-view sparse student (`force_dense=False`) run with `blur_in_train = True` (exact kernel parity).
   - Replace `v6`'s `spatial_gate = 0.0` normal blind spot with:
     $$\text{spatial\_gate} = 0.25 + 0.75 \cdot \operatorname{clamp}(\text{mask}_f + \text{boundary}_{5\times 5},\, \max=1.0),$$
     giving pruned background regions `0.25x` dense-teacher KL regularization while keeping `1.0x` on lesion cores and boundaries.

3. **Optimizer (`AdamW`), Learning Rates, & Normalized `ZeroOriginFamilySafeAnchor`:**
   - Optimizer parameter groups:
     - Visual adapters (`RepConvLoRAV7`, `DualCLIPAnchoredWideHeadsV7`, `CompactAttentionGatewayV7`, `CalibratedDualKernelDecoderV7`): `lr = 5e-4` (with `weight_decay = 1e-4` on input projections/convs; `0.0` on `m_i_w`, `id_scale`, `lora_B*`, `LayerNorm`, `decoder`, `direction_logits`, `dcs_raw_gamma`).
     - Text & prompt adapters (`StageTextAlignerV7`, `SafeProtoCoPSV7`): **`lr = 5e-5`** (`weight_decay = 0.0` on `lora_Bs`, `lns`, `out_proj`, embeddings).
     - Scheduler: `StepLR(step_size=1, gamma=0.9)` (`15` epochs default), keeping `protocops_*` `base_lr` undecayed during `E1–E3` (`alpha=0.0` warmup).
   - **Normalized `ZeroOriginFamilySafeAnchor` (`rho = 0.10`):**
     Divide each family's raw anchor gradient by $\sqrt{N_{\text{fam, anchored}}}$ (normalizing dimensional scaling across parameter counts, matching `A15`'s `R_med` scaling philosophy) with `anchor_lambda = 0.05`, and support optional `--anchor_reference_path` (Epoch-1 shared warm-start snapshot for `stage_ln`, `m_i_w`, `id_scale`, `LayerNorm`s while keeping `Zero-Origin = 0.0` on residual outputs `lora_B*`, `out_proj`).

4. **Generic Physics-Informed Source Augmentations (`src/data.py`, `ZSADSourceTrainDataset` Only):**
   Applied purely on source industrial training images (`VisA` / `MVTec`) with **zero target-dataset constants**:
   - `RandomGrayscale(p=0.30)`: breaks RGB saturation dependency (`VisA sat=0.39` $\to$ achromatic `sat=0.0` scans).
   - `RandomSmoothBiasField(p=0.40, scale_range=(0.65, 1.35))`: low-frequency 2D smooth multiplicative illumination/shading gradient (simulates coil/depth shading without changing masks).
   - `RandomWindowGammaContrast(p=0.40, gamma=(0.60, 1.60), contrast=(0.45, 1.0))`: breaks high-contrast positive-polarity shortcuts (`VisA median +88.01`) and trains sensitivity to low-contrast focal lesions.
   - `RandomMultiplicativeSpeckle(p=0.25, sigma=(0.03, 0.08))`: $I \leftarrow \operatorname{clip}(I \cdot (1 + \mathcal{N}(0, \sigma^2)), 0, 255)$ (breaks `VisA` `grad_in/out = 1.95x` edge-gradient shortcut under coherent speckle).

---

## 3. Exact Tensor-by-Tensor Parameter Budget & Checkpoint Footprint

### 3.1 Rule R3 Justification & Protocol Amendment
`frozen_plan.md` originally set a `<= 1.2M` / `>= 10x` threshold for `v6`. Under **Rule R3**, exceeding `1.15M` is justified because the `VisA -> MVTec` forensic audit and 5-axis domain-gap analysis proved that `v6`'s `rank=32` heads + `groups=16` depthwise-only convs collapsed by `-4.91 pp` Pixel AP (`rank <= 32` cannot span `768-D` or fix L8/L16 `W_0` misalignment, and `groups=16` lacks cross-channel spatial mixing). **`v7-VPR` sets total trainable parameters at `1,946,908` (`1.95M`, `7.43 MB` FP32)** (`1,946,899` base + `+9` `VPRDomainGates`)—comfortably **`< 10 MB`**, **`5.12x` lighter than original `ACD-CLIP` (`N=3`: `9.96M`), `6.82x` lighter than original `ACD-CLIP` (`N=4`: `13.28M`), and `7.24x` lighter than `ACD-CLIP++` (`14.10M`)**.

### 3.2 Complete Verified Tensor-by-Tensor Table (`G=3, D_v=1024, D_t=768`)

Verified directly via `nextgen_acd_clip\.venv\Scripts\python.exe` (`verify_v7_spec.py`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`):

| Family | Module / Submodule | Tensor Name | Shape | Count (Per Inst) | Instances | Total Params |
|---|---|---|---|---:|---:|---:|
| `rep_conv_lora` | `dw_adapters.{0..2}` | `lora_A` | `(1024, 24)` | `24,576` | `3` | `73,728` |
| `rep_conv_lora` | `dw_adapters.{0..2}` | `conv_3x3.weight` | `(24, 24, 3, 3)` | `5,184` | `3` | `15,552` |
| `rep_conv_lora` | `dw_adapters.{0..2}` | `conv_3x3.bias` | `(24,)` | `24` | `3` | `72` |
| `rep_conv_lora` | `dw_adapters.{0..2}` | `conv_5x5.weight` | `(24, 24, 5, 5)` | `14,400` | `3` | `43,200` |
| `rep_conv_lora` | `dw_adapters.{0..2}` | `conv_5x5.bias` | `(24,)` | `24` | `3` | `72` |
| `rep_conv_lora` | `dw_adapters.{0..2}` | `id_scale` | `(1, 24, 1, 1)` | `24` | `3` | `72` |
| `rep_conv_lora` | `dw_adapters.{0..2}` | `lora_B` | `(24, 1024)` | `24,576` | `3` | `73,728` |
| `m_i_w` | `m_i_w.{0..2}` | `i_w` | `(1, 1, 1024)` | `1,024` | `3` | `3,072` |
| `seg_wide_head` | `task_heads.seg_proj.{0..2}` | `stage_ln.weight, bias` | `(1024,), (1024,)` | `2,048` | `3` | `6,144` |
| `seg_wide_head` | `task_heads.seg_proj.{0..2}` | `lora_A_lin, lora_B_lin` | `(1024,32), (32,768)` | `57,344` | `3` | `172,032` |
| `seg_wide_head` | `task_heads.seg_proj.{0..2}` | `lora_A_nl, bias_A_nl, lora_B_nl` | `(1024,64), (64,), (64,768)` | `114,752` | `3` | `344,256` |
| `seg_layer_norms` | `task_heads.seg_layer_norms.{0..2}` | `weight, bias` | `(768,), (768,)` | `1,536` | `3` | `4,608` |
| `det_wide_head` | `task_heads.det_proj.{0..2}` | `stage_ln.weight, bias` | `(1024,), (1024,)` | `2,048` | `3` | `6,144` |
| `det_wide_head` | `task_heads.det_proj.{0..2}` | `lora_A_lin, lora_B_lin` | `(1024,32), (32,768)` | `57,344` | `3` | `172,032` |
| `det_wide_head` | `task_heads.det_proj.{0..2}` | `lora_A_nl, bias_A_nl, lora_B_nl` | `(1024,64), (64,), (64,768)` | `114,752` | `3` | `344,256` |
| `det_layer_norms` | `task_heads.det_layer_norms.{0..2}` | `weight, bias` | `(768,), (768,)` | `1,536` | `3` | `4,608` |
| `stage_text_align` | `text_aligner` | `lns (w,b), lora_As, lora_Bs` | `(768,)x2, (768,16), (16,768)` | `26,112` | `3` | `78,336` |
| `compact_qk` | `attn_gateway.vision_text_q.{0..2}` | `weight, bias` | `(128, 768), (128,)` | `98,432` | `3` | `295,296` |
| `compact_qk` | `attn_gateway.vision_text_k.{0..2}` | `k_down.weight, k_up.weight` | `(64, 768), (128, 64)` | `57,344` | `3` | `172,032` |
| `query_subspace_dcs` | `attn_gateway.dcs_branches.{0..2}` | `pre_norm, down, scan.out, up, post_norm` | `d_a=128, d_s=64` | `21,248` | `3` | `63,744` |
| `query_subspace_dcs` | `attn_gateway` | `dcs_raw_gamma` | `(3,)` | `3` | `1` | `3` |
| `direction_logits` | `attn_gateway.dcs_branches.{0..2}` | `scan.direction_logits` | `(4,)` | `4` | `3` | `12` |
| `safe_protocops` | `safe_protocops` | `proj_n/a/c, embeds, out_proj` | `d_p=24, D_t=768` | `73,896` | `1` | `73,896` |
| `scale_decoder_gate` | `decoder` | `gate_raw_scale/bias, conf_scale/bias` | `(1,) x 4` | `4` | `1` | `4` |
| **`v7` Base Subtotal** | **Base `v7` Submodules** | — | — | — | — | **`1,946,899`** |
| **FINAL (`v7-VPR`)** | **All Adapter Submodules (with `+9` `vpr_gates` below)** | **Adapter-Only `state_dict`** | **FP32 (`7.43 MB`)** | — | — | **`1,946,908`** |

**Footprint Comparison:**
- `ACD-CLIP` (`N=4`): `13,283,360` (`13.28M`, `6.82x` larger than `v7-VPR`)
- `ACD-CLIP` (`N=3`): `9,960,978` (`9.96M`, `5.12x` larger than `v7-VPR`)
- `ACD-CLIP++` (`A15`, `N=3`): `14,102,031` (`14.10M`, `7.24x` larger than `v7-VPR`)
- `nextgen_acd_clip` `v6`: `1,010,679` (`1.01M`, `3.86 MB`)
- **`nextgen_acd_clip` `v7-VPR`: `1,946,908` (`1.95M`, `7.43 MB` raw FP32 tensor bytes `< 10 MB` checkpoint limit)**

---

## 4. Verification Plan for `frozen_plan.md` Invariants & Kill Criteria (`M1`–`M4`)

### 4.1 Automated CPU Unit & Structural Invariant Gates (`.venv\Scripts\python.exe -m pytest`)
1. **`M1` (Folding Parity, Parameter Bounds & Hook Safety):**
   - `RepConvLoRAV7` unfolded vs folded `.eval()` max abs diff `< 1e-5` (verified `8.196e-08`).
   - `CLIPAnchoredWideHeadV7` unfolded vs folded `.eval()` max abs diff `< 1e-5` (verified `3.099e-06`), Step-0 diff vs frozen `ln_post @ W_0` `< 1e-6`, zero `base_gate` cancellation, and zero `Lat_LN`.
   - `FactorizedKeyProj` unfolded vs folded diff `< 1e-5`.
   - Full-model end-to-end folded vs unfolded `.eval()` parity `< 1e-5` AND `model.eval(); model.load_adapter_state_dict(sd)` post-load hook synchronization check.
   - `Shared-Simplex` cross-stage noun projection leakage `< 1e-6`.
   - Checkpoint `adapter_state_dict()` serialized `.pth` file size `< 10 MB` (`~7.4–7.8 MB` with metadata) and exact `1,946,908` trainable params (`0` frozen CLIP keys).
2. **`M2` (`SafeProtoCoPSV7` & `StageTextAlignerV7`):**
   - `0` Text Transformer calls across `forward_predict(..., test_mode=True)` after `precache_dataset_prototypes`.
   - Exact `0.0` prototype change under `+1e4` sink token corruption.
   - `alpha=0` (`E1–E3`) completely freezes `safe_protocops` (`grad is None`, `lr == 0.0`).
   - Dual-gate check: shifted normal image (`p_top5=0.68, gap_1=0.02`) gives exact `0.0` `delta_anom`; anomalous defect (`p_top5=0.78, gap_1=0.35`) activates `delta_anom`; `||delta_norm||_2 <= 0.08`; `loss_det` yields non-zero gradient on `safe_protocops` (no `.detach()`).
   - `L_kg` and `L_k` receive non-zero gradient wrt `text_aligner` anchored to `t0_raw.detach()`.
3. **`M3` (`Sink-V7`, Spherical-KMeans Prop. 2, & `CalibratedDualKernelDecoderV7`):**
   - `Sink-V7` catches corner sinks (`(0,0)`), catches 2-patch adjacent sink pairs, rejects 1D high-norm lines and coherent 1-patch specular glares, supports `> 8` sinks (`max_sinks=24`), and releases subsided sinks (`< 2.5 * med`).
   - Direct sink leakage `== 0.0` (both value and gradient) in `inpaint_sink_tokens_3x3`, `sink_excluded_gap_det_pool`, and `QuerySubspaceDCS`.
   - Prop. 2 `+log N_m` attention L1 error `< 1e-6` and block output error `< 1e-5` at $\epsilon_{\text{bg}}=0$ (FP32 and BF16 autocast) with spherical K-means clustering (`M=4`).
   - `CalibratedDualKernelDecoderV7`: `blur_in_train=True` yields non-zero gradients on all 4 gate params; `w_fine < 0.25` on normal weak-FP maps and `> 20%` broad lesions; `w_fine > 0.70` on `1%` sharp lesions; zero `domain` string dependency.
4. **`M4` (Losses, 4-View TTA Distill, Anchor Budget & Physics Augmentations):**
   - `518x518` `HPA-DSR-V7` produces non-zero gradient (`> 1e-5`) on normal-image peaks and `> 0.0` gradient directly adjacent (`1–3 px`) to anomalous mask boundaries.
   - `PosOnlyBinaryDiceLoss` returns `0.0` on normal images without affecting anomalous Dice gradients.
   - `compute_tta_distillation_loss` applies `0.25` spatial weight on normal/background pixels and `1.0` on foreground/boundary.
   - `ZeroOriginFamilySafeAnchor` (`rho=0.10`) enforces `max_effective_ratio <= 0.10` across all `v7` families on a real 2-image `VisA` batch, with `0` gradients on `clipmodel.*`.
   - Physics augmentations in `ZSADSourceTrainDataset` are deterministic under `seed_everything` and preserve binary masks.

### 4.2 Cross-Industrial Dev (`VisA -> MVTec`) Ablation & CUDA Throughput Gate Protocol
- **Evaluation Contract:** Strictly `evaluator_mode = "benchmark_exact"`, `metric_thresholds = None`, `pixel_stride = 1`, reporting Macro & Pooled Pixel AUROC, Pixel AP, PRO (`FPR <= 0.30`), ECE (15-bin), Image AUROC/AP (`cls_only`, `hybrid`, `industrial`), plus `pmax_norm` and `det_norm` per-class diagnostics.
- **Dev Ablation Ladder (`VisA -> MVTec`, `E*=15`, `Seeds 0, 1, 2`):**
  1. `V7_A1_heads_conv`: `RepConvLoRAV7` + `DualCLIPAnchoredWideHeadsV7` + `StageTextAlignerV7` (`t0_raw` regularized) + `CompactAttentionGatewayV7` (dense, `use_protocops=False`, `fixed_7x7`). Must match or exceed `A15_1View` (`45.16%` Pixel AP, `86.27%` PRO) with `pmax_norm < 0.35`.
  2. `V7_A2_protocops`: + `SafeProtoCoPSV7` (`lr=5e-5`, dual gate, active `loss_det`). Must beat `V7_A1` AND `shuffle_protocops_delta=True` control (`M2`).
  3. `V7_A3_sparse_late`: + Late-Tier `(16, 20)` `keep=(0.55, 0.35)` + spherical K-means (`M=4`) (`M3`). Must preserve `<= 0.5 pp` vs dense `V7_A2` while passing `CUDA_THROUGHPUT_GATE` (`>= 1.5x` speedup vs `A15_1View`, `>= 6.0x` vs `A15_4TTA` at `batch_size >= 4`).
  4. `V7_A4_decoder`: + `CalibratedDualKernelDecoderV7` (`blur_in_train=True`).
  5. `V7_A5_full`: + `518x518 HPA-DSR-V7` + `PosOnlyDice` + `0.25`-BG 4-View TTA Distill + Physics Augmentations.
- **Confirmatory Target Evaluation:** Locked single checkpoint `E*` evaluated once across the 6-dataset Medical target suite reporting all three holdout cohorts (`Full Protocol`, `image_exclusion_sensitivity`, `cluster_disjoint_holdout`) via paired `Seed x Image` and `Seed x Cluster` bootstrap (`B=2,000`) and Holm-Bonferroni correction.

---

## 5. Phased Implementation Roadmap (For User Approval)

**Strict Boundary:** No code edits occur until the user approves this `v7` specification. Once approved, execute in 5 sequential phases with disjoint module ownership:

### Phase 1: Core Module Redesign (`nextgen_acd_clip/src/modules/` & `src/config.py`)
- **`nextgen_acd_clip/src/config.py`**:
  - Update `DEFAULT_PRUNING_LAYERS = (16, 20)`, `DEFAULT_KEEP_RATIOS = (0.55, 0.35)`, `SINK_MAX_COUNT = 24`, add `SINK_MAX_COS_INCOHERENCE = 0.45`, `SINK_EXTREME_NORM_RATIO = 10.0`, `DEFAULT_BG_CLUSTER_MODE = "spherical_kmeans"`.
- **`nextgen_acd_clip/src/modules/dw_rep_conv_lora.py`**:
  - Implement `RepConvLoRAV7` (`r=24`, `groups=1` `conv_3x3` + `conv_5x5` + `id_scale` -> single `5x5` folded conv) and default `AddWeight(..., change_x=True)`.
- **`nextgen_acd_clip/src/modules/clip_anchored_heads.py`**:
  - Implement `CLIPAnchoredWideHeadV7` (`stage_ln`, fixed `1.0 * W_0`, foldable `r_lin=32`, zero-init `r_nl=64` without `Lat_LN`) and `DualCLIPAnchoredWideHeadsV7`; keep `StageTextAligner` (`r=16`) compatible with `t0_raw` regularization.
- **`nextgen_acd_clip/src/modules/query_subspace_dcs.py`**:
  - Update defaults to `attn_dim=128, scan_dim=64, key_rank=64`; in `CompactAttentionGateway.forward_stage`, replace `q_clean = 0` on sink positions with `inpaint_sink_tokens_3x3(q_patch, ~non_sink_mask)` before `QuerySubspaceDCS`.
- **`nextgen_acd_clip/src/modules/sink_safe_pruning.py`**:
  - Implement `identify_norm_sink_tokens_v7` (zero-pad valid counts, 2-patch `5x5` pair, cosine incoherence guard, `max_sinks=24`).
  - Implement deterministic `spherical_kmeans_bg_clusters` (`M=4`, 3 cosine iterations) inside `gather_tokens_with_bg_clusters` (`bg_cluster_mode="spherical_kmeans"`).
  - Implement `CalibratedDualKernelDecoderV7` (`blur_in_train=True`, `g_conf`, 3-basis `(3x3@0.6, 7x7@1.0, 9x9@1.35)`, domain-tag free).
- **`nextgen_acd_clip/src/modules/lite_protocops.py`**:
  - Implement `SafeProtoCoPSV7` (`proto_dim=24`, dual gate `(p_top5 > 0.65) & (gap_1 > 0.15)`, tanh norm caps `0.08`/`0.25`); update `compute_dual_space_regularization` to anchor both `t0_aligned` and `synth_text`/`main_text` to `t0_raw`.
- **`nextgen_acd_clip/src/modules/pillar3_training.py`**:
  - Implement `hpa_dsr_v7_loss` (`518x518` normal `topk_5% + 0.25*pmax` to `0.0`, anomalous `ReLU(hard_bg - hard_fg.mean() + 0.05)`).
  - Update `compute_tta_distillation_loss` (`spatial_gate = 0.25 + 0.75 * clamp(mask_f + boundary, max=1.0)`).
  - Update `ZERO_ORIGIN_FAMILY_NAMES`, `classify_anchor_origin_policy`, and `ZeroOriginFamilySafeAnchor` (normalize raw anchor gradient by `sqrt(N_fam_anchored)`, add `stage_ln` & `bias_A_nl` policies).

### Phase 2: Model Assembly, Source Augmentations & Training Loop (`src/model.py`, `src/data.py`, `src/train.py`, `src/evaluate.py`)
- **`nextgen_acd_clip/src/model.py`**:
  - Wire `v7` modules into `SparseSubProtoCoPSACDCLIP` (keep class name / `load_adapter_state_dict` / `get_architecture_config` backwards-structured with `arch_version="v7"`), remove `main_text[s_idx].detach()` in `det_logit`, pass `t0_raw_batch` into `compute_dual_space_regularization`, unify `stage_cur_sink_mask` persistence release (`>= 2.5 * med & isolated & incoherent`).
- **`nextgen_acd_clip/src/data.py`**:
  - Add `RandomGrayscale(0.30)`, `RandomSmoothBiasField(0.40)`, `RandomWindowGammaContrast(0.40)`, and `RandomMultiplicativeSpeckle(0.25)` to `ZSADSourceTrainDataset` (strictly source-only, `ZSADTestDataset` untouched).
- **`nextgen_acd_clip/src/train.py` & `src/evaluate.py`**:
  - Implement `PosOnlyBinaryDiceLoss` + `hpa_dsr_v7_loss(out["seg_out"], masks)` (`lambda_hpa = 0.25`); update `build_optimizer` (`lr=5e-4` visual, `protocops_lr=5e-5`, `text_align_lr=5e-5`); bump `CHECKPOINT_SCHEMA_VERSION = 4` with `v7` fields in `validate_resume_contract` and checkpoint loader in `src/evaluate.py`.

### Phase 3: Benchmark Runner & Ablation Registry (`skills/zsad-benchmark/scripts/`)
- **`nextgen_acd_clip/skills/zsad-benchmark/scripts/run_benchmark.py`**:
  - Update `ABLATION_ARMS` defaults to `v7` (`pruning_layers="16,20"`, `keep_ratios_eval="0.55,0.35"`, `bg_cluster_mode="spherical_kmeans"`, `decoder_mode="adaptive"`), preserving `PRE_REGISTERED_ABLATION_ARMS` structure and `CUDA_THROUGHPUT_GATE` checks.
- **`nextgen_acd_clip/skills/zsad-benchmark/scripts/aggregate_runs.py`**:
  - Update efficiency gate constant `PARAM_REDUCTION_MIN_X` (if enforced in script) to reflect `v7`'s Rule-R3 `<= 2.2M` / `< 10 MB` / `>= 5x vs orig` / `>= 7x vs A15` contract alongside `>= 1.5x` CUDA throughput speedup.

### Phase 4: CPU Test Suite Modernization (`nextgen_acd_clip/tests/`)
- Update `test_m1_parity.py`, `test_m2_protocops.py`, `test_m3_sink_and_prop2.py`, `test_m4_backward_and_familysafe.py`, `test_v6_domain_gap_and_stats.py` (and add `test_v7_redesign.py`) to test all `M1`–`M4` kill criteria, corner/2-patch/1D-wire sink behavior, `518x518` `HPA-DSR-V7` boundary/normal grads, `CalibratedDualKernelDecoderV7` gradients + normal-FP suppression, `SafeProtoCoPSV7` dual gating, and `1,946,899` (`7.43 MB < 10 MB`) param/checkpoint bounds.
- Run full CPU pytest suite (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`).

### Phase 5: Cross-Industrial Dev (`VisA -> MVTec`) & CUDA Gate Validation
- Run `V7_A1` $\to$ `V7_A5_full` ablations and `CUDA_THROUGHPUT_GATE` (`batch >= 4`) on `VisA -> MVTec` Dev, verifying Pixel AP `>= A15_1View (45.16%)`, PRO `>= 86.27%`, `pmax_norm < 0.35`, `det_norm` calibrated, `M2` beat static & shuffled controls, and CUDA speedup `>= 1.5x` vs `A15_1View` / `>= 6x` vs `A15_4TTA` before locking `E*` for confirmatory evaluation.


---

## 6. v7-VPR Integration Addendum (`1,946,908` Params)

To unify zero-shot robustness across **Industrial (`MVTec`, `VisA`)** and **OOD Medical (`CT`, `MRI`, `OCT`, `Endoscopy`)** without any dataset-specific heuristics or domain tags, `v7-VPR` integrates 3 Visual Place Recognition (VPR) mechanisms into the architecture (`CHECKPOINT_SCHEMA_VERSION = 4`, FP32 payload `7.43 MB < 10 MB`, `> 5.0x` reduction vs `ACD-CLIP++`'s `11.11M`):

1. **SALAD Soft-Routed Dustbin ([sink_safe_pruning.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py)):**
   - Computes `compute_soft_dustbin_weights(tokens_bnd, sink_mask, grid_side=37)` assigning `1.0` to detected `Sink-V7` tokens and soft dustbin weight `w_dust <= 0.90` on uniform dead outer image borders (with a safety floor preserving `>= 16` non-sink effective tokens).
   - Used strictly to clean `normal_proto` in Stage-1 prototype extraction (`extract_stage1_prototypes(..., w_dust=w_dust)`) and the denominator of `det_pool` (`dustbin_cleaned_dual_gem_det_logits`), keeping `100%` of `seg_out` spatial tokens untouched for pixel AP / PRO.

2. **AnyLoc 75% Normal-Bank VLAD ([sink_safe_pruning.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py), [model.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py)):**
   - Extracts `M=4` deterministic Spherical K-Means centroids exclusively from the bottom-75% lowest-risk Dustbin-cleaned normal tokens (`compute_normal_bank_vlad_residual`).
   - Supplies bounded `r_vlad_01` to token-pruning priority `(0.4 * d_glob + 0.4 * risk + 0.2 * r_vlad_01)` at `DEFAULT_PRUNING_LAYERS = (16, 20)` (`DEFAULT_KEEP_RATIOS = (0.55, 0.35)`), and injects `z_vlad` into `seg_flat[..., 1]` gated by `1.5 * tanh(vlad_raw_gamma)` (zero-initialized, `+3` trainable params across 3 stages in `VPRDomainGates`).

3. **Dual-Scale GAP + Centered-GeM ([sink_safe_pruning.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py), [model.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py)):**
   - Replaces raw top-k max-pooling for `det_logit` with Dustbin-cleaned global average pooling (`GAP`) plus `Centered-GeM` over strictly positive `3x3`-smoothed margin excess `e = softplus(m_loc - m_base - 0.5) + 1e-4`.
   - Controlled by bounded learnable parameters `raw_p` (`p in (1.5, 4.5)`, init `3.0`) and `raw_beta` (`beta = 2.0 * tanh(raw_beta)`, init `0.0`), adding `+6` trainable params (`VPRDomainGates` total `+9` params).

### Exact `v7-VPR` Parameter Budget Breakdown
- `dw_rep_conv_lora`: `209,496` (`AddWeight`, `lora_rank=24`, `groups=1`)
- `clip_anchored_heads`: `1,044,864` (`stage_ln(1024)` + fixed `1.0*W_0` + foldable `r_lin=32` + zero-init `r_nl=64`)
- `task_layer_norms`: `9,216`
- `stage_text_align`: `78,336`
- `compact_qk_and_dcs`: `531,087` (`attn_dim=128`, `scan_dim=64`, `key_rank=64`, sink-inpainted `q_for_dcs`)
- `lite_protocops`: `73,896` (`SafeProtoCoPSV7`, `proto_dim=24`, dual gate + `tanh` norm caps `0.08/0.25`)
- `scale_decoder_gate`: `4` (`CalibratedDualKernelDecoderV7`, `blur_in_train=True`)
- `vpr_gates`: `9` (`3` VLAD gammas + `3` GeM `raw_p` + `3` GeM `raw_beta`)
- **Total Trainable Parameters:** **`1,946,908`** (`active_requires_grad == 1,946,908`)
