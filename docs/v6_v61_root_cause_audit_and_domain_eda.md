# `nextgen_acd_clip` Stage 1 Technical Audit: `v6` & `v6.1` Root-Cause Analysis, Source EDA, Domain Gap & Literature Synthesis

**Provenance & Scope:**
- **Part I (Mathematical & Architectural Root-Cause Audit):** Read-only code & math audit of `nextgen_acd_clip/src/` (`v6`), empirical `VisA -> MVTec` Dev failure (`outputs/stage1a/runs.jsonl`, `outputs/stage1a/*.npz`), proposed `v6.1` patches, and direct comparison against `ACD-CLIP-Plus/` (`A15`) and `nextgen_acd_clip/frozen_plan.md`. All local probes executed on CPU (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`).
- **Part II (Quantitative Source EDA, Domain Gap & Literature Audit):** Direct local measurements across all `2,162` real images (`962` normal, `1,200` abnormal) and `1,200` masks in `VisA` (`data/VisA_20220922`), stub verification of `MVTec` (`data/mvtec_ad`, `1,725` rows), and frozen OpenAI CLIP `ViT-L/14@336px` (`518×518` input, `37×37 = 1,369` patch grid) token geometry across a stratified `36`-image `VisA` subset (`1` normal + `2` abnormal per class across all `12` classes).
- **Target Isolation & Compliance:** 100% read-only on repository source/tests/data; zero `Medical-6` data or manifest access; zero Modal runs; all medical modality analyses are derived strictly from medical imaging physics and peer-reviewed literature across generic modalities (**CT**, **MRI**, **OCT**, **Endoscopy**).

---

## Executive Summary & Root-Cause Thesis

On `VisA -> MVTec` Cross-Industrial Dev (`outputs/stage1a/runs.jsonl:2,7`), `A5_full` achieved slightly higher Pixel AUROC (`90.65%` vs `90.04%`, `+0.61 pp`) than `ACD-CLIP-Plus` (`A15_1View`), yet collapsed by **`-4.91 pp` Pixel AP (`40.25%` vs `45.16%`)**, **`-2.15 pp` PRO (`84.12%` vs `86.27%`)**, and **`-3.31 pp` Pooled Pixel AP (`19.70%` vs `23.01%`)**, with Pooled Image AUROC dropping to **`61.97%`**.

Cross-referencing `outputs/stage1a/a5_full.npz` vs `a15_1view.npz` and auditing `nextgen_acd_clip/src/` (`v6`) against `ACD-CLIP-Plus` (`A15`) exposes **four compounding representation/optimization failures**:
1. **Unanchored, domain-shifted class offsets & normal-image false-positive hallucinations:** Normal MVTec images exhibit `pmax_norm = 0.49–0.92` (`cable: 0.912`, `toothbrush: 0.924`, `transistor: 0.828`, `screw: 0.727`, `pill: 0.670`, `capsule: 0.585` vs `A15`: `0.000–0.323`), while `det_norm` varies wildly across unseen classes (`grid: 0.070` to `screw: 0.990`).
2. **Structural misalignment with `ACD-CLIP-Plus`'s text-vision interface (`v6` Group 2 & 3):** `ACD-CLIP-Plus` projects image patches via an unconstrained width-256 `MLPAdapter` into 768-D and extracts intermediate text features (`L4, L8, L12`) through trainable `text_adapter.layer_norms` **without** `ln_final @ text_projection`, using a **stationary class-level** Hybrid Soft Prompt (`lr=5e-5`). By contrast, `v6` freezes `ln_post @ visual.proj` (`W_0`) inside a rank-32 bottleneck with `lat_ln`, forces `L4, L8` text through `L12`-calibrated `ln_final @ text_projection` + unregularized `StageTextAligner`, and introduces per-image transductive prompt synthesis (`LiteProtoCoPS`, `lr=5e-4`) whose normal residual is **ungated** and whose abnormal gate fires on domain-shifted normal maps.
3. **Token pruning & decoder mismatches (`v6` Group 1):** `v6` prunes `40%`/`65%` of tokens at L12/L16 using untrained variance/rough-risk scores before L13–L24 self-attention, merges heterogeneous industrial quadrants (`n_bg_clusters=4`) pre-`ln_1` (causing `1.98x` Jensen norm inflation) and broadcasts identical quadrant deltas back into `DWRepConvLoRA`, while leaving `ScaleAdaptiveDualKernelDecoder` **disabled in training (`blur_in_train=False`, dead `gate_raw_scale`/`gate_bias` gradients)** and triggering sharp `3x3` (`w_fine = 0.957`) on normal images with sparse false positives.
4. **Weakened & mis-scoped background suppression (`v6` Group 4):** `v6` replaces `A15`'s full-resolution `518x518` `HPA-DSR` (`hard_background.mean()` on normal images, margin vs `hard_foreground.mean()`) with an unblurred `37x37` loss that excludes a `3x3` patch ring (`~42px` radius) around defects, anchors `l_neg` to a fixed constant `0.50` instead of `pos_scores`, caps normal-image `top-5%` penalty at `floor=0.08`, and sets `spatial_gate=0.0` on normal images in 4-View TTA distillation.

Crucially, **all four proposed `v6.1` fixes (`nbr_3rd` & local risk veto; `SwiGLU` & `W_0` decay; `Focal-MAD` & orthogonal projection; focal tail loss & intra-image relative margin) only patch symptoms while breaking core invariants (Proposition 1 folding, Zero-Origin CLIP anchoring, corner/edge sink geometry, and dataset-level calibration)**.

Meanwhile, direct `VisA` source EDA (`N = 2,162`) and frozen CLIP `ViT-L/14@336px` token probing (`N = 36` stratified) establish the physical and geometric constraints that any architectural redesign must satisfy: `83.92%` of `VisA` lesions occupy `< 1%` of image area (`25.0% < 1` ViT patch, `14.42%` have zero `core_pos >= 0.25` patches), ViT sinks emerge sharply between L8 and L12 (peaking at L16 with `max/med = 33.21×` and up to `12` raw spikes `> cap=8`), frozen CLIP exhibits inverted foreground–background patch-text margins at L16/L24, and the Industrial→Medical domain gap spans bimodal scale (`<1–4%` focal CT/MRI vs `7–30%+` broad OCT/Endoscopy), low soft-tissue contrast / bidirectional polarity, multiplicative speckle & specular glare, anatomical symmetry/black borders, and achromatic modality shift.

---

# Part I — Independent Mathematical & Architectural Root-Cause Audit (`v6` & Proposed `v6.1` vs. `ACD-CLIP-Plus` `A15`)

## 1. Group 1 Audit: Sink Filtering, Neighbor Compensation, Token Pruning & Dual-Kernel Decoder

### 1.1 Exact Math, Gradient Flow & Hidden Assumptions in `v6`

1. **Spatial-Isolation Sink Discovery & Corner Padding Bias**  
   - *Locations:* `nextgen_acd_clip/src/modules/sink_safe_pruning.py:41-114` (`identify_norm_sink_tokens`), `src/model.py:466-526` (`_compute_token_norms_and_nbr`, `_detect_dynamic_sinks_fast`), `src/model.py:663-705` (cumulative tracking).
   - *Math:* Let $n_i = \|x_i\|_2$ (`detach().float()`). A patch $i$ is flagged iff:
     $$n_i \ge 4.5 \cdot \operatorname{median}_j(n_j) \quad \wedge \quad n_i \ge 1.8 \cdot \bar{n}_{\mathcal{N}_8(i)}, \qquad \text{vetoed if } \hat{r}_i > 0.72 \wedge n_i < 8.0 \cdot \operatorname{median}_j(n_j).$$
   - *Hidden Bug 1 (Replicate-padding contamination at borders/corners):* `nbr_mean` is computed as `(avg_pool2d(pad(n2d, 1, "replicate"), 3) * 9 - n2d) / 8` (`sink_safe_pruning.py:82-83`, `src/model.py:479-480`). At corner `(0,0)`, `replicate` padding inserts **3 copies** of $n_{0,0}$ into the 8 neighbor slots, yielding $\bar{n}_{\mathcal{N}_8(0,0)} = \frac{3 n_{0,0} + 2 n_{0,1} + 2 n_{1,0} + n_{1,1}}{8}$. For a border sink at $4.6\times$ median (`46` vs `10`), `ratio = 1.957` (barely clearing `1.8`; if a single neighbor is `20`, ratio drops to `1.77 < 1.8` and misses the sink).
   - *Hidden Bug 2 (Circularity of `risk_veto` under domain shift):* `_detect_dynamic_sinks_fast` (`src/model.py:493-526`) computes $\hat{r}_i = \operatorname{softmax}(10 \cdot \tilde{z}_i^\top T_0)[1]$. At L12 (`n_groups=3`, `risk_stage_idx=None`), $\tilde{z}_i$ uses frozen `ln_post @ visual.proj` against aligned Text L12 `T_0`. On out-of-domain industrial images where normal textures yield $\hat{r}_i > 0.72$ (e.g., `cable`, `toothbrush`, `transistor` where `pmax_norm = 0.83–0.92`), real sinks with $n_i \in [4.5, 8.0) \cdot \operatorname{med}$ are **vetoed and leak into `seg_clean`/`det_tokens_raw`**; conversely, subtle unseen defects with $\hat{r}_i < 0.72$ lose veto protection if they form a sharp 1-patch norm spike.
   - *Hidden Bug 3 (`cum_sink_mask` vs `stage_cur_sink_mask` desync):* At `src/model.py:710-721`, `Pre-Conv Sink Shield` (`dense_for_dw`) and `seg_clean` and `sink_excluded_gap_det_pool` use `stage_cur_sink_mask`, whereas `vit_grid` (`line 715`) freezes `cum_sink_mask` to `dense_in` and `select_keep_indices` (`line 766`) reserves a mandatory keep slot (`1e6`) for every token in `cum_sink_mask` forever—even after its norm drops below `2.5 * med_cur` (`line 670`).

2. **Proposition-2 Variance Scoring, Pre-LN Quadrant Merging & Blind Delta Broadcast**  
   - *Locations:* `sink_safe_pruning.py:117-136` (`compute_prop2_variance_scores`), `139-156` (`score_patches_for_pruning`), `179-264` (`gather_tokens_with_bg_clusters`), `334-355` (`propagate_merged_bg_delta`), `src/model.py:648-830`.
   - *Math & Failure Mode:*
     - At Layer 12 (`is_prune_1`, `n_groups=3`), `d_glob_12 = 1 - cos(u_i, \bar{u}_{\text{non-sink}})` (`sink_safe_pruning.py:129-130`) ranks patches purely by **untrained L12 cosine distance from the global patch mean**. When the object occupies a large fraction of the image (`cable`, `metal_nut`, `pill`, `capsule`) or sits against a complex background, subtle low-contrast defect patches lie close to $\bar{u}$ and are **permanently pruned at L12** (`candidate_mask=active_keep_mask` at `src/model.py:795` blocks recovery at L16), depriving them of L13–L24 self-attention.
     - `gather_tokens_with_bg_clusters(..., n_bg_clusters=4)` partitions pruned tokens by **fixed geometric $18 \times 18$ quadrants** (`_quadrant_cluster_masks`, `sink_safe_pruning.py:179-191`) and averages them **before `block.ln_1`**. In industrial objects (`cable`, `transistor`, `metal_nut`), a single $18\times 18$ quadrant mixes metallic/plastic foreground parts, shadows, and background, violating Prop. 2's small-$\epsilon_{\text{bg}}$ bound and creating a `1.98x` Pre-LN Jensen norm inflation (`techlead_review_gemini.md:158`).
     - `propagate_merged_bg_delta` (`sink_safe_pruning.py:334-355`) then adds a **single uniform vector** $\Delta_q = \bar{x}_{q,\text{cur}} - \bar{x}_{q,\text{prev}}$ to *every* pruned patch in quadrant $q$ before feeding the reconstructed `37x37` grid into `DWRepConvLoRA` (`3x3 + 5x5` spatial conv) at L16 and L24.

3. **`ScaleAdaptiveDualKernelDecoder` (Dead Train Branch & Inverted Normal-Image Gate)**  
   - *Locations:* `sink_safe_pruning.py:499-592`, `src/model.py:90, 914-920`, `src/train.py:631`.
   - *Hidden Bug 1 (Dead gradients & Train/Eval discrepancy):* `SparseSubProtoCoPSACDCLIP.__init__` sets `blur_in_train: bool = False` (`src/model.py:90`), and `src/train.py:631` never overrides it. In `ScaleAdaptiveDualKernelDecoder.forward()` (`sink_safe_pruning.py:568`), `if not test_mode and not self.blur_in_train: smoothed = mean_logits` **bypasses `compute_w_fine()` and both Gaussian kernels during all 15 training epochs**! Thus:
     - `decoder.gate_raw_scale` and `decoder.gate_bias` receive **`grad = None` for the entire training run** (remaining frozen at `(1.0, 0.0)`).
     - Training optimizes **unblurred** logits while evaluation applies data-dependent `3x3`/`7x7` Gaussian smoothing (mismatching `A15`, which uses fixed `7x7, sigma=1.0` at eval in `ACD-CLIP-Plus/model/adapter.py:474-482`).
   - *Hidden Bug 2 (Normal-image false-positive amplification):* `compute_w_fine` (`sink_safe_pruning.py:538-555`) computes `a_hat = q_sum^2 / (n_cells * q_sq_sum)` where `q = relu(m_loc - max(med + 2.5*mad, 0))` and `w_fine = sigmoid(-scale * (logit(a_hat) - logit(0.03)) + bias)`. On a synthetic normal map where *all* margins are strictly negative (`test_v6_domain_gap_and_stats.py:212-222`), `has_pos=False` triggers fallback `a_hat=0.50` (`w_fine < 0.05`). **On real normal MVTec images with sparse false positives** (`pmax_norm = 0.58–0.92`, e.g., a `2x2` false-positive cluster on `cable`/`toothbrush`), `has_pos=True` and `a_hat = 4/1369 = 0.0029 < 0.03`, yielding **`w_fine = 0.9567`** (live CPU probe `G1_w_fine_normal_with_4patch_FP = 0.95667`). The decoder switches to sharp `3x3` (`sigma=0.6`) on normal images, **preserving false-positive peaks instead of suppressing them with `7x7` (`sigma=1.0`)**.

### 1.2 Mathematical Audit of Proposed `v6.1` Fixes (`nbr_3rd` & Local Risk Veto)

- **`nbr_3rd` (3rd-order neighbor norm ratio):** Replacing `nbr_mean` with the 3rd-largest (or 3rd-smallest) neighbor in the $3\times 3$ window breaks two critical invariants:
  1. **Corner-sink blindness under `replicate` padding:** At any corner `(0,0)`, `F.pad(..., mode="replicate")` places **3 copies** of $n_{0,0}$ inside the $3\times 3$ neighborhood. Thus the 1st, 2nd, and 3rd largest neighbors all equal $n_{0,0}$, so `n_{0,0} / nbr_3rd_largest = 1.0 < 1.8`, making corner sink detection **impossible**.
  2. **1D industrial-edge false positives:** A thin 1-patch-wide linear feature (`cable` wire, `grid` mesh, `transistor` pin, `screw` edge) has at most **2** high-norm neighbors along the line and **6** low-norm background neighbors. Our probe (`task-68`) shows that for a 1D line at `5x` median norm (`50` vs `10`), `norm / nbr_mean = 2.5`, whereas **`norm / nbr_3rd_largest = 5.0`** (`2x` higher!), turning thin object structures into apparent "isolated sinks" that get inpainted away and frozen in `cum_sink_mask`.
- **Local risk veto:** Conditioning sink veto on local neighborhood $\hat{r}_{\mathcal{N}(i)}$ still relies on uncalibrated Stage-0/1/L12 zero-shot probabilities $\hat{r} = \operatorname{softmax}(10 \tilde{z}^\top T_0)[1]$. Where `v6` already has `pmax_norm = 0.83–0.92` on `cable`/`transistor`/`toothbrush`, local risk veto either lets true norm sinks slip through when `seg` hallucinates, or fails to protect subtle defects where $\hat{r} < \text{thresh}$.

### 1.3 Symptom → Root Cause Mapping (Group 1)

| # | **(Heuristic / Symptom being patched → Root Cause at representation / data level)** | Citations & Quantitative Evidence |
|---|---|---|
| **G1-1** | **(`nbr_3rd` neighbor order-statistic to avoid 2-patch sink masking → Register tokens in ViT-L/14@336 arise from oversampled `37x37` background scratchpad patches, while 1D industrial structures naturally have `<= 2` high-norm neighbors and replicate-padded corners have 3 self-copies)** | `sink_safe_pruning.py:78-84`, `src/model.py:478-480`. Probe (`task-68`): 1D line ratio jumps `2.5 -> 5.0` under `nbr_3rd`; corner `replicate` yields `ratio = 1.0` under `nbr_3rd_largest`. |
| **G1-2** | **(Local risk veto in sink discovery → Circular dependence on uncalibrated zero-shot `rough_risk` computed from `ln_post @ visual.proj` and domain-shifted `T_0` before adapter alignment)** | `src/model.py:483-526`, `sink_safe_pruning.py:92-95`. `techlead_review_gemini.md:170`: `VisA` Stage-1 `fg_mean_risk=0.4633` vs `bg_mean_risk=0.4423`; MVTec `pmax_norm=0.912` (`cable`). |
| **G1-3** | **(Prune L12/L16 tokens via global cosine variance `d_glob` + quadrant merging `n_bg_clusters=4` + uniform delta broadcast → Heterogeneous industrial foreground/background mix within $18\times 18$ quadrants violates Prop. 2 small-$\epsilon_{\text{bg}}$, induces `1.98x` Pre-LN Jensen norm inflation, and locks out subtle defects from L13–L24 attention)** | `sink_safe_pruning.py:117-136, 179-264, 334-355`, `src/model.py:726-800`. `techlead_review_gemini.md:158`: `pre_ln_norm_inflation_x = 1.9788`, `dense_bg_attn=0.2278` vs `prop=0.0790`. Contrast `ACD-CLIP-Plus/model/adapter.py:293-330` (dense 1,369 tokens through L24). |
| **G1-4** | **(Eval-only MAD `ScaleAdaptiveDualKernelDecoder` with `blur_in_train=False` → Dead gate parameters (`grad=None`) in training + train/eval logit mismatch + `a_hat < 0.03` triggers `w_fine = 0.957` (`3x3`) on normal images with sparse false positives instead of `7x7` smoothing)** | `sink_safe_pruning.py:532-575`, `src/model.py:90, 914-920`. Probe (`task-68`): `G1_w_fine_normal_with_4patch_FP = 0.9567`. Contrast `ACD-CLIP-Plus/model/adapter.py:474-482` (always `7x7, sigma=1.0` for Industrial). |

---

## 2. Group 2 Audit: Nonlinear `CLIPAnchoredHeads`, Weight `W_0`, `DWRepConvLoRA`, `StageTextAligner` & `QuerySubspaceDCS`

### 2.1 Exact Math, Gradient Flow & Hidden Assumptions in `v6` vs `ACD-CLIP-Plus` (`A15`)

1. **`DWRepConvLoRA` vs `ConvLoraAdapter` & `AddWeight` (`change_x=False` vs `True`)**  
   - *`ACD-CLIP-Plus` (`model/adapter_modules.py:46-132`, `model/adapter.py:61-76, 314-320`):* `ConvLoraAdapter` runs two parallel **full-channel** linear conv-LoRA paths (`3x3` and `5x5`, `1024 -> 16 -> 8 -> 16 -> 1024`) merged by `1x1 Conv2d(2048 -> 1024)` (`fusion_conv`), rescales `adapt_out` strictly to `||t||_2`, and blends via `AddWeight(change_x=True)`: `x_out = (1 - i_w) * x + i_w * adapt_out` (`i_w = 0.20`).
   - *`v6` (`dw_rep_conv_lora.py:12-135`, `src/model.py:150-153, 412-425`):* `DWRepConvLoRA` replaces `ConvLoraAdapter` with a **depthwise-only** (`groups=16`) `3x3 + 5x5 + id_scale` bottleneck followed by `SiLU` and `lora_B` (`init=0`), scaled by `t_norm / sqrt(||adapt_out||^2 + 1.0)` and blended with `AddWeight(change_x=False)`: `x_out = x + i_w * scaled_adapt`.
   - *Mathematical consequence:* Because `3x3` and `5x5` are **depthwise** (`groups=16`), spatial mixing happens independently within each of the 16 rank-1 projections *without* cross-channel spatial mixing (`8x16` conv in `A15`), and `SiLU` after the conv prevents cross-channel spatial linearity. Moreover, `ZeroOriginFamilySafeAnchor` anchors `lora_B` to `0` (`pillar3_training.py:220`), bounding the residual's spatial rank to $\le 16$.

2. **`CLIPAnchoredLowRankHead` (`nonlinear=True`), `base_gate` & `LayerNorm` Scale Cancellation**  
   - *`ACD-CLIP-Plus` (`model/adapter.py:166-177, 336-351`, `model/adapter_modules.py:8-20`):* `seg_proj` and `det_proj` are **`MLPAdapter(1024, 768, 256)`** (`Linear(1024,256) -> LeakyReLU -> Linear(256,768)`), followed by `LayerNorm(768)` and `F.normalize` (`det` uses `F.normalize(LN(proj)).mean(dim=1)`). **There is NO frozen `ln_post @ visual.proj` (`W_0`)**!
   - *`v6` (`clip_anchored_heads.py:12-130, 193-231`, `src/model.py:427-436`):*
     $$h = \operatorname{LN}_{\text{post}}(x), \quad y = g_s \cdot (h W_0) + s \cdot \operatorname{LeakyReLU}_{0.1}\!\big(\operatorname{LN}_{32}(h A)\big) B, \quad z = \operatorname{F.normalize}\!\big(\operatorname{LN}_{768}(y)\big)$$
     with `init_base_gate` $g_s = [0.25, 0.625, 1.0]$ across stages $s \in \{0, 1, 2\}$.
   - *Three severe mathematical flaws in `v6`:*
     1. **Broken Proposition 1 single-matmul folding:** `nonlinear=True` (`Lat_LN + LeakyReLU`) makes `CLIPAnchoredLowRankHead` **unfoldable** into $W_{\text{eff}}$ (`clip_anchored_heads.py:72-73` literally drops `A, B` from `effective_weight()`!).
     2. **Stage-0 domain-drift amplification via `LayerNorm` scale invariance:** Since $\operatorname{LN}_{768}(c \cdot u) = \operatorname{LN}_{768}(u)$ for $c > 0$, setting $g_0 = 0.25$ at Stage 0 (Layer 8) vs $g_2 = 1.0$ at Stage 2 (Layer 24) means:
        $$\operatorname{LN}_{768}\!\big(g_s (h W_0) + \Delta_s(h)\big) = \operatorname{LN}_{768}\!\left(h W_0 + \frac{1}{g_s}\Delta_s(h)\right).$$
        Stage 0 amplifies its rank-32 learned residual $\Delta_0(h)$ by **`4.0x` relative to $W_0$**—precisely at Layer 8 where `ln_post @ W_0` is *already* out-of-distribution (OpenAI CLIP trained `ln_post @ W_0` only on Layer 24 `[CLS]`).
     3. **`Lat_LN(h @ A)` destroys anomaly amplitude before `LeakyReLU`:** Normalizing the 32-D latent vector to mean 0, variance 1 *per patch* forces every normal background patch and every anomalous patch to enter `LeakyReLU(0.1)` and `lora_B` with identical Euclidean norm $\sqrt{32}$, preventing the nonlinear branch from outputting near-zero residual on normal patches.

3. **`StageTextAligner` & `t0_mode="clip_proj"` vs `ACD-CLIP-Plus` Text Stream**  
   - *`ACD-CLIP-Plus` (`model/adapter.py:700-731`):* Passes tokens through the 12-layer Text Transformer with `TextLoraAdapter`, extracts EOS at layers `4, 8, 12`, and applies **trainable `text_adapter["layer_norms"][i]` (768-D)**—**NOT** `ln_final` and **NOT** `text_projection`!
   - *`v6` (`src/model.py:318-342`, `clip_anchored_heads.py:132-190`):*
     - In `t0_mode="clip_proj"`, `encode_frozen_text_levels` passes **intermediate Layer 4 and Layer 8** text features through frozen `ln_final @ text_projection` (which is calibrated only for Layer 12!).
     - Then `StageTextAligner` applies a rank-16 nonlinear MLP (`LN_768 -> Linear(768,16) -> LeakyReLU -> Linear(16,768)`) on `[2, 768]` class embeddings.
     - **Critical Unregularized Drift Bug (`src/model.py:861, 931-936`):** `t0_batch` already contains `self.text_aligner(t0_raw)` (`src/model.py:383`). Yet `LiteProtoCoPS.compute_dual_space_regularization` (`src/model.py:931`) computes `L_kg` and `L_k` against **`t0_batch` (post-`StageTextAligner`), NOT `t0_raw`**! Thus `StageTextAligner` has **zero `L_kg`/`L_k` regularization** anchoring it to frozen CLIP text, allowing it to overfit the 12 `VisA` training classes.

4. **`CompactAttentionGateway` & `QuerySubspaceDCS` (`query_subspace_dcs.py:12-216`)**  
   - *`Shared-Simplex` (`line 209`):* `w_stage = 0.5 * (w_n + w_a)` forces normal and abnormal text stage mixtures to be identical (unlike `A15`'s independent `weights_normal, weights_abnormal` in `adapter.py:621-624`), preventing stage-specific abnormal vs normal weighting (e.g., relying on L12 semantic abstraction for abnormal while using L4/L8 texture for normal).
   - *`QuerySubspaceDCS` (`lines 53-63, 175-179`):* `q_clean` zeros sink tokens *before* `FourDirectionCumulativeScan` (`cumsum(dim) / steps`), so cumulative averages still dilute adjacent patches across sink positions (minor) and `attn_dim=112, scan_dim=48` (`scale = 84.66` vs `A15`'s `256` & `128.0`).

### 2.2 Mathematical Audit of Proposed `v6.1` Fixes (`SwiGLU` Bottleneck & `W_0` Decay)

1. **`SwiGLU` Bottleneck (`(SiLU(h W_g) \odot (h W_u)) W_d`)**  
   - **Breaks Proposition 1 & Efficiency Invariants:** `SwiGLU` remains strictly non-foldable at eval and adds an extra `1024 x r` projection (`W_g` and `W_u`) across all 6 task heads (`+196,608` parameters at `r=32`, pushing total trainable params from `1.015M` to **`~1.21M`**, breaching the `<= 1.2M` `frozen_plan.md` endpoint!).
   - **Rank Bottleneck Remains Unfixed:** Even with `SwiGLU`, the output map $y_{\Delta} = (\dots) W_d$ still factors through $W_d \in \mathbb{R}^{r \times 768}$, so $\operatorname{rank}(\text{im}(y_\Delta)) \le r = 32$ (`8x` lower than `A15`'s `256`-wide `MLPAdapter` and `24x` lower than `W_0`'s `768`). Swapping `LeakyReLU(0.1)` for `SwiGLU` only increases training-class expressivity inside the same rank-32 subspace, accelerating source (`VisA`) memorization without fixing intermediate-layer `ln_post @ W_0` mismatch.

2. **`W_0` Decay (decaying `base_gate` or $W_0$ contribution toward `0`)**  
   - **Exact LayerNorm Amplification Proof (Live Probe Verified):** Because `seg_layer_norms` and `det_layer_norms` (`src/model.py:430, 436`) follow `CLIPAnchoredLowRankHead`, decaying `base_gate` $g \to 0$ yields:
     $$\operatorname{LN}_{768}\!\big(g (h W_0) + \Delta(h)\big) = \operatorname{LN}_{768}\!\left(h W_0 + \frac{1}{g}\Delta(h)\right).$$
     Our CPU probe (`task-68`: `G2_W0_decay_equiv_to_delta_amp_diff = 0.000264`, shift `2.692`) confirms that decaying $g: 1.0 \to 0.2$ is **algebraically identical to multiplying the rank-32 `VisA`-fitted residual $\Delta(h)$ by $5\times$**!
   - **Breaks Zero-Origin CLIP-Anchored Invariant:** As $g \to 0$, the head collapses into a pure rank-32 MLP disconnected from CLIP's 768-D open-vocabulary geometry (`W_0`), destroying zero-shot generalization on unseen MVTec/Medical-6 classes.

### 2.3 Symptom → Root Cause Mapping (Group 2)

| # | **(Heuristic / Symptom being patched → Root Cause at representation / data level)** | Citations & Quantitative Evidence |
|---|---|---|
| **G2-1** | **(`SwiGLU` bottleneck in `CLIPAnchoredLowRankHead` to increase head capacity → `r=32` rank cap + per-token `Lat_LN(32)` normalization forces nonzero constant-norm drift on normal patches and cannot span 768-D, while `ln_post @ W_0` is applied to out-of-distribution L8/L16 tokens)** | `clip_anchored_heads.py:44-50, 115-121`, `src/model.py:427-436`. Breaks Prop. 1 folding and adds `+197k` params (`>1.2M` limit). Contrast `ACD-CLIP-Plus`: width-256 `MLPAdapter` without `ln_post @ W_0` (`adapter.py:166-171`). |
| **G2-2** | **(`W_0` decay to reduce frozen `W_0` interference at early layers → `LN(g*W_0 + delta) == LN(W_0 + delta/g)` means decaying `base_gate` amplifies source-fitted `delta` by `1/g` and destroys CLIP's 768-D zero-shot anchor; actual interference comes from forcing L8/L16 into `L24`-calibrated `ln_post @ W_0`)** | `clip_anchored_heads.py:118-121, 214`, `src/model.py:430, 436`. Probe (`task-68`): `G2_W0_decay_equiv_to_delta_amp_diff = 2.64e-4`, shift `2.69`. |
| **G2-3** | **(`StageTextAligner` MLP on cached `t0_raw` → Intermediate text layers `L4, L8` were passed through `L12`-only `ln_final @ text_projection`, and `StageTextAligner` sits *outside* `L_kg`/`L_k` regularization (`compute_dual_space_regularization` compares to post-aligner `t0_batch`))** | `src/model.py:338-341, 383, 861, 931-936`, `clip_anchored_heads.py:178-190`. Contrast `ACD-CLIP-Plus/model/adapter.py:727-731` (trainable `layer_norms` on raw L4/L8/L12 EOS, no `ln_final @ text_projection`). |

---

## 3. Group 3 Audit: `LiteProtoCoPS` & Per-Image Adaptation

### 3.1 Exact Math, Gradient Flow & Hidden Assumptions in `v6` vs `ACD-CLIP-Plus` (`A15`)

1. **Per-Image Prototype Feedback Loop vs Stationary Class-Level Prompts**  
   - *`ACD-CLIP-Plus` (`A15`, `model/soft_prompt.py`, `utils.py:302-391`, `run_h2_clean_factorial.sh:44-52`):* Uses a **class-level, image-independent** Hybrid Soft Prompt (`main_text = normalize((1 - alpha) * hard_text + alpha * soft_text)` with `alpha_max = 0.20`, `soft_prompt_lr = 5e-5`, `L_kg = 0.01`, `L_k = 0.002`). **Every test image of class $c$ (normal or anomalous) is scored against the identical decision hyperplane.**
   - *`v6` (`lite_protocops.py:10-276`, `src/model.py:731-746, 868-911`, `src/train.py:190`):*
     1. Extracts Stage-1 (Layer 16) `normal_proto` ($\text{softmax}(-10 p_{\text{anom}})$) and `abnormal_proto` ($\text{softmax}(+10 p_{\text{anom}})$ over top-5% = 68 patches), plus `anom_confidence = top_risk.mean()`.
     2. Synthesizes `delta = out_proj(SiLU(h_states + group_embed + state_embed))`, gated by:
        $$c_{\text{anom}} = \operatorname{clamp}\!\left(\frac{\text{anom\_confidence} - 0.50}{0.30},\, 0,\, 1\right), \qquad \Delta_{\text{norm}} = \delta_{:,0}, \quad \Delta_{\text{anom}} = c_{\text{anom}} \cdot \delta_{:,1}.$$
     3. Trains `lite_protocops` with `protocops_lr = 5e-4` (**10x higher** than `A15`'s `5e-5`!), and feeds `main_text[s_idx].detach()` into `det_logit` (`src/model.py:909`).

2. **Four Mathematical Failure Modes in `v6` `LiteProtoCoPS`**  
   - **Failure 3A (`delta_norm` is completely ungated):** At `lite_protocops.py:225`, `delta_norm = delta[:, :, 0, :]` applies unconditionally even when `anom_confidence = 0.0` (verified in `task-68`: `G3_norm_proto_drift_at_conf0 = 0.0339` even with random `out_proj`). On unseen MVTec normal images, shifting `T_normal(I)` alters the `T_anom - T_normal` margin per image based on `VisA`-fitted `proj_norm(normal_proto)`.
   - **Failure 3B (Unbounded normal false-positive trigger of `c_anom` under domain shift):** Because `anom_confidence` is the raw mean of top-5% `p_anom` from Stage 1 (`L16`), any global domain-shift offset on unseen MVTec classes (`cable: pmax_norm=0.912`, `toothbrush: 0.924`, `transistor: 0.828`, `screw: 0.727`) pushes `anom_confidence > 0.50–0.80` on **100% defect-free normal images**, activating `delta_anom` and creating a **positive-feedback hallucination loop** into both `seg` and `det`!
   - **Failure 3C (Detached `det` supervision & biased `VisA` latent space):** Because `src/model.py:909` detaches `main_text` in `det_logit`, `LiteProtoCoPS` never receives image-level classification feedback (`loss_det`) to prevent `T(I)` from collapsing normal vs abnormal image scores.
   - **Failure 3D (`raw_eos_ln` vs `clip_proj`):** Under `t0_mode="clip_proj"` (`src/model.py:339`), `L4` and `L8` text pass through `L12`-calibrated `ln_final @ text_projection`. Switching to `raw_eos_ln` removes `text_projection` (closer to `A15`), **but breaks alignment with `CLIPAnchoredLowRankHead`'s `base_proj = visual.proj` (`W_0`)** unless `W_0` is removed—an inherent architectural contradiction between Group 2 and Group 3!

### 3.2 Mathematical Audit of Proposed `v6.1` Fixes (`Focal-MAD` & Orthogonal Projection)

1. **`Focal-MAD` (MAD-standardized salience gating $z_i = \frac{p_i - \operatorname{med}(p)}{1.4826 \cdot \operatorname{MAD}(p)}$)**  
   - **Anti-calibrated across multi-material normal objects vs broad defects (Live Probe Verified):**
     - *Bimodal Normal Failure:* Normal industrial assemblies (`cable`, `transistor`, `toothbrush`, `pcb`) contain distinct sub-parts (e.g., 5% shiny pins/bristles at `p=0.65` vs 95% body/background at `p=0.10`). Because `95%` of patches determine `med` and `MAD` ($\approx 0.02$), **`Focal-MAD` yields `z = 26.30`** (`task-68`: `G3_MAD_z_top5pct_bimodal_normal = 26.298`) on a **completely normal image**!
     - *Large/Low-Contrast Defect Failure:* When a defect covers $\ge 25\text{–}35\%$ of an image (`hazelnut`, `metal_nut`, `carpet`, `tile`), the anomaly tail inflates `MAD`, **suppressing `z` down to `6.86`** (`G3_MAD_z_top5pct_35pct_defect = 6.857`, nearly `4x` *lower* than the normal bimodal image!).
     - *Flat-Map Noise Singularity:* On uniform normal backgrounds where `p_anom` saturates near `0.0` or `0.99`, `MAD -> 0` and $z_i$ blows up on floating-point rounding noise.

2. **Orthogonal Projection of $\Delta T(I)$**  
   - **Case A (Projecting $\Delta T$ orthogonal to $T_0$):** Since `synth = normalize(T_0 + \Delta)`, first-order Taylor expansion on $S^{767}$ gives $\operatorname{normalize}(T_0 + \Delta) - T_0 = (I - T_0 T_0^\top)\Delta + \mathcal{O}(\|\Delta\|^2)$. Thus projecting $\Delta$ orthogonal to $T_0$ is algebraically redundant for small $\Delta$.
   - **Case B (Projecting $\Delta T$ orthogonal to the discrimination axis $d_0 = T_{0,\text{anom}} - T_{0,\text{norm}}$):**
     1. Adding an orthogonal perturbation $u_\perp \perp d_0$ and renormalizing $T' = \operatorname{normalize}(T_0 + u_\perp)$ **shrinks** $\|T' \cdot d_0\|$ by $\cos\theta = (1 + \|u_\perp\|^2)^{-1/2}$ while tilting the hyperplane into the 766-D subspace **orthogonal to $d_0$**, where unseen target background features (`MVTec` / `Medical-6`) have unregularized random dot products $\langle \tilde{z}, u_\perp \rangle$!
     2. If $\Delta_{\text{norm}} \neq \Delta_{\text{anom}}$ in the orthogonal subspace, $\Delta_{\text{anom}} - \Delta_{\text{norm}}$ **still shifts the normal-vs-abnormal decision boundary** for any patch with nonzero component along $u_\perp$!

### 3.3 Symptom → Root Cause Mapping (Group 3)

| # | **(Heuristic / Symptom being patched → Root Cause at representation / data level)** | Citations & Quantitative Evidence |
|---|---|---|
| **G3-1** | **(`Focal-MAD` gating in `LiteProtoCoPS` to stop global positive-offset triggers → Multi-material normal objects (`cable`, `transistor`, `toothbrush`) have 5% minority parts giving `z = 26.3` while 35% defects inflate `MAD` giving `z = 6.86`; root cause is trying to synthesize per-image boundaries from VisA-biased Stage-1 `seg_tokens` without target normal calibration)** | `lite_protocops.py:32-74, 220-228`, `src/model.py:869-882`. Probe (`task-68`): `G3_MAD_z_top5pct_bimodal_normal = 26.30` vs `35pct_defect = 6.86`. `stage1a/a5_full.npz`: `pmax_norm = 0.912` (`cable`), `0.924` (`toothbrush`). |
| **G3-2** | **(Orthogonal projection of `LiteProtoCoPS` $\Delta T(I)$ → Renormalization already projects tangent to $T_0$, while projecting $\perp (T_{0,\text{anom}} - T_{0,\text{norm}})$ tilts the classifier into the uncalibrated 766-D orthogonal subspace; root cause is ungated `delta_norm`, `10x` excessive `protocops_lr=5e-4`, and per-image prompt feedback vs `A15`'s stationary class-level prompt)** | `lite_protocops.py:225-234`, `src/train.py:190`, `src/model.py:909` (`main_text.detach()`). Contrast `ACD-CLIP-Plus`: stationary class-level `SoftPromptLearner` at `lr=5e-5` (`run_h2_clean_factorial.sh:48`). |

---

## 4. Group 4 Audit: Background Suppression Loss, Ranking Margin, 4-View TTA Distill, `StepLR` & `AdamW`

### 4.1 Exact Math, Gradient Flow & Hidden Assumptions in `v6` vs `ACD-CLIP-Plus` (`A15`)

1. **`BinaryFocalLoss` & `BinaryDiceLoss` (`src/train.py:122-151, 176-179`)**  
   - `BinaryDiceLoss(smooth=1.0)` on normal images (`mask=0`, 44.5% of `VisA`) computes $1 - \frac{1}{\sum_{i=1}^{268324} p_i + 1}$. At average $p_i = 0.05$ ($\sum p_i = 13,416$), **`loss = 0.999925` and `grad_abs_max = 5.55e-9`** (`task-68`: `G4_dice_normal_518_loss`). Thus `dice_fg` is **dead on normal images**, and `BinaryFocalLoss(gamma=2.0)` suppresses background pixels with $p < 0.30$ by $(1 - p_t)^2 \le 0.09$.

2. **`hard_background_patch_ranking_loss` (`HPA-DSR` in `v6`, `pillar3_training.py:64-158`) vs `ACD-CLIP-Plus` (`utils.py:417-464`)**  
   Comparing the exact equations reveals why `v6` fails to suppress hard background false positives:
   - **`ACD-CLIP-Plus` (`utils.py:417-464`):** Operates on **`518x518` `seg_pred`**, computes `hard_background = topk_5%(bg_pixels)`, and:
     - On **normal images**: minimizes `hard_background.mean()` **all the way to `0.0`** (constant linear gradient `1 / k_top`!).
     - On **anomalous images**: minimizes `F.relu(hard_background - hard_foreground.mean() + 0.05).mean()` with **NO spatial exclusion ring** around the defect!
   - **`v6` (`src/train.py:297-302`, `pillar3_training.py:64-158`):** Operates on **`37x37` `seg_probs_37`** and introduces **three severe blind spots**:
     1. **42px Boundary Exclusion Ring (`pillar3_training.py:93-105`):** `core_pos = frac_pos >= 0.25` drops partial defect boundary patches from `pos_grid`, while `dilated_pos = max_pool2d(any_pos, 3x3)` excludes **an entire 3x3 patch ring (~42px radius)** around every defect from `valid_neg_grid`! Verified in `task-68`: **`G4_hpa_near_boundary_grad = 0.0`**! Every boundary false positive—the primary driver of PRO and Pixel AP degradation—receives **zero `HPA-DSR` gradient**.
     2. **Fixed `base = 0.50` Anchor in `l_neg` (`pillar3_training.py:145-149`):** Despite selecting `hard_neg` via `pos_scores.min() - 0.10`, `l_neg = logaddexp(0, logsumexp(40 * (hard_neg - 0.50))) / 40` penalizes `hard_neg` **against the fixed constant `0.50`**, NOT against `pos_scores`! Whenever an inverted pair has `pos_scores = 0.10 < hard_neg = 0.14 < floor_a = 0.15`, `l_bg = 0.0` AND `d(l_neg)/dp \propto sigmoid(40*(0.14 - 0.50)) = 5.57e-7 \approx 0`!
     3. **Weak `floor` Cutoff in `_bg_floor_penalty` (`pillar3_training.py:119-129`):** On normal images, `_bg_floor_penalty` ignores all patches with $p \le 0.08$ (`floor_n = 0.08`; `floor_a = 0.15` on anomalous images at `0.5x` weight). With `hpa_dsr_lambda = 0.15`, background peaks up to `0.08–0.15` are tolerated freely during training and amplified at evaluation under domain shift.

3. **4-View TTA Distillation (`src/train.py:314-341`, `pillar3_training.py:458-487`)**  
   - **Zero spatial gate on normal images (`pillar3_training.py:471, 478-481`):** Because `spatial_gate = clamp(mask_f + boundary_5x5, max=1.0)`, **100% of normal images and ~98% of background pixels in anomalous images receive `0.0` spatial distillation gradient**! Thus the sparse student (`keep_ratios=(0.60, 0.35)` with `propagate_merged_bg_delta`) is **never distilled to match the dense 4-view teacher on background/normal regions**—leaving pruning-induced background artifacts completely uncorrected!
   - **Train-mode unblurred teacher:** Because `blur_in_train=False`, `teacher_seg` is unblurred, while at eval `ScaleAdaptiveDualKernelDecoder` applies adaptive blur.

4. **`AdamW` Groups, `StepLR` & `ZeroOriginFamilySafeAnchor` (`src/train.py:182-254`, `pillar3_training.py:240-443`)**  
   - `AdamW` (`weight_decay=1e-4`) vs `A15`'s `Adam` (`wd=0.0`): `v6` correctly exempts `m_i_w`, `decoder`, `LayerNorm`, `lora_B`, `out_proj` from `wd`, while applying `wd=1e-4` to `lora_A`, `dw_3x3/5x5`, `vision_text_q/k`.
   - **Anchor Scaling Mismatch:** `v6` copies `A15`'s `anchor_lambda = 0.0021633926715180626` (`src/train.py:263`), which in `A15` (`h2_clean/contract.py:30-33, 437`) was calibrated *with* a global denominator `sum ||theta_ref||^2 = 23.11^2` (`R_med = 23.11`), whereas `v6` (`pillar3_training.py:303`) omits the denominator (`0.5 * total_sq`), inflating raw anchor gradients until clipped by `rho=0.10`.
   - **Missing `anchor_reference_path` / `E1` Warm-Start:** `A15` anchors to a **converged Epoch-1 shared checkpoint** (`run_h2_clean_factorial.sh:92-109`), whereas `v6` anchors `lora_B` to literal `0.0` at Step 0, creating a constant tug-of-war pulling `lora_B` back to zero output (`gradient ratio <= 0.10` every step).

### 4.2 Mathematical Audit of Proposed `v6.1` Fixes (Focal Tail Loss & Intra-Image Relative Ranking Margin)

1. **Focal Tail Loss (boosting penalty on high-$p_{\text{anom}}$ background tail on `VisA`)**  
   - **Treats Symptom & Hurts Calibration / Faint Lesions:** Sharpening background suppression exclusively on `VisA` training textures pushes logits more negative on VisA-like patterns without fixing the **cross-class cosine offset** (`det_norm` spanning `0.070` on `grid` to `0.990` on `screw`) caused by `ln_post @ W_0`, `StageTextAligner`, and `LiteProtoCoPS`. Stronger tail suppression also drives overconfident logit margins (`seg_flat = 10 * cos`, exacerbating `ECE = 0.264` in `A5_full`) and risks suppressing faint target lesions (`metal_nut` scratches, Medical-6 low-contrast lesions) whose features overlap source background tails.

2. **Intra-Image Relative Ranking Margin ($\max(0, p_{\text{neg}} - p_{\text{pos}} + m)$ within each image)**  
   - **Three Structural Failure Modes:**
     1. **Undefined on 44.5% of source images (normal images):** Normal images have `pos_scores.numel() == 0`, so intra-image relative ranking provides **zero signal** to prevent `pmax_norm = 0.912` (`cable`) or `0.924` (`toothbrush`).
     2. **Shift-invariance breaks Dataset-Level Pixel AP & PRO:** Benchmark `Pixel AP` and `PRO` pool scores across **all** normal and anomalous images of a class. An intra-image margin $\text{pos}_A > \text{neg}_A + m$ is invariant to per-image additive score shifts $c_I$: if anomalous image $A$ has `(pos=0.55, neg=0.40)` and normal image $B$ has `neg=0.80` (no `pos`), intra-image ranking loss is **0**, yet dataset-level `Pixel AP` and `PRO` collapse!
     3. **Retains the 42px `dilated_pos` blind spot if run on `37x37`:** As long as `valid_neg_grid = ~dilated_pos` excludes the `3x3` ring around `any_pos`, near-boundary false positives remain unranked against `pos_scores`.

### 4.3 Symptom → Root Cause Mapping (Group 4)

| # | **(Heuristic / Symptom being patched → Root Cause at representation / data level)** | Citations & Quantitative Evidence |
|---|---|---|
| **G4-1** | **(Focal tail loss to push down background tail probabilities → `BinaryDiceLoss(smooth=1.0)` gives `grad = 5.55e-9` on normal 518x518 images, `BinaryFocalLoss(gamma=2)` suppresses `p<0.3` by `<=0.09x`, and `_bg_floor_penalty` stops at `floor=0.08/0.15`; meanwhile cross-class `det_norm` drift (`0.070`–`0.990`) comes from `W_0` + `StageTextAligner` + `LiteProtoCoPS`)** | `src/train.py:122-151`, `pillar3_training.py:119-129`. Probe (`task-68`): `G4_dice_normal_518_loss = 0.999925, grad_abs_max = 5.55e-9`. Contrast `A15`: `hard_background.mean()` down to `0.0` (`utils.py:456`). |
| **G4-2** | **(Intra-image relative ranking margin to fix `v6` `l_neg` anchored at `base=0.50` → Intra-image ranking is undefined on normal images (`44.5%` of VisA), invariant to cross-image score offsets that ruin dataset-level Pixel AP/PRO, and still blind to the `42px` `dilated_pos` boundary ring on `37x37`)** | `pillar3_training.py:93-105, 140-156`. Probe (`task-68`): `G4_hpa_near_boundary_grad = 0.0`. Contrast `A15`: `518x518` `HPA-DSR` without `3x3` patch dilation (`utils.py:442-463`). |
| **G4-3** | **(Normal-image `spatial_gate=0.0` in 4-View TTA Distill to avoid teacher hallucination → Sparse student (`0.60, 0.35`) with quadrant `propagate_merged_bg_delta` receives ZERO dense-teacher supervision on pruned background patches (`~98%` of pixels), leaving pruning-induced false positives uncorrected)** | `pillar3_training.py:466-481`, `src/train.py:314-341`. |

---

## 5. Forensic Explanation of `VisA -> MVTec` Dev Failure (`-4.91 pp` Pixel AP & `-2.15 pp` PRO)

From `outputs/stage1a/runs.jsonl:2,7` and per-class extraction from `outputs/stage1a/a15_1view.npz` vs `a5_full.npz`:

| Metric (`VisA -> MVTec`, `cls_only`) | `A15_1View` (`ACD-CLIP-Plus`) | `A5_full` (Stage 1A) | Delta (`A5 - A15`) |
|---|---:|---:|---:|
| **Macro Pixel AUROC** | `90.04%` | `90.65%` | **`+0.61 pp`** |
| **Macro Pixel AP** | `45.16%` | `40.25%` | **`-4.91 pp`** |
| **Macro PRO (`FPR <= 0.30`)** | `86.27%` | `84.12%` | **`-2.15 pp`** |
| **Pooled Pixel AP** | `23.01%` | `19.70%` | **`-3.31 pp`** |
| **Macro Image AUROC / AP** | `86.91% / 93.89%` | `86.00% / 93.19%` | `-0.91 pp / -0.70 pp` |

### Per-Class Breakdown (`a15_1view.npz` vs `a5_full.npz` & `runs.jsonl:7`)

| MVTec Class | `A5` Pixel AP (`runs.jsonl`) | `A5` PRO (`runs.jsonl`) | Img-level Pixel AP (`A15` $\to$ `A5`) | `pmax_norm` (`A15` $\to$ `A5`) | `det_norm` (`A15` $\to$ `A5`) | Primary Failure Mechanism |
|---|---:|---:|---:|---:|---:|---|
| **`cable`** | `9.16%` | `54.78%` | `39.69` $\to$ `20.14` (`-19.56`) | `0.028` $\to$ **`0.912`** | `0.627` $\to$ **`0.987`** | Normal multi-color cable assembly triggers extreme `pmax` & `det` saturation (`0.91–0.99`), plus thin wire edges vulnerable to sink/pruning loss. |
| **`transistor`** | `11.84%` | `54.36%` | `31.53` $\to$ `37.06` (`+5.52`) | `0.323` $\to$ **`0.828`** | `0.615` $\to$ **`0.863`** | Normal pins/body have `pmax_norm=0.828`, collapsing dataset-level Pixel AP (`11.84%`) & PRO (`54.36%`) when normal images pool with anomalous ones. |
| **`toothbrush`** | `12.99%` | `78.56%` | `53.10` $\to$ `23.01` (`-30.09`) | `0.005` $\to$ **`0.924`** | `0.564` $\to$ `0.668` | Normal dense bristles trigger `pmax_norm=0.924` (`185x` higher peak than `A15`), destroying precision in the top recall tail. |
| **`metal_nut`** | `27.49%` | `77.02%` | `70.63` $\to$ `67.47` (`-3.16`) | `0.009` $\to$ **`0.487`** | `0.600` $\to$ `0.483` | `Pixel AUROC = 73.57%`; specular metallic notches & flipped/color defects mis-ranked by L12 variance pruning & uncalibrated `det` (`0.483` vs `0.653`). |
| **`pill`** | `27.96%` | `89.05%` | `69.72` $\to$ `47.48` (`-22.24`) | `0.086` $\to$ **`0.670`** | `0.585` $\to$ **`0.943`** | Normal red-speckled pill triggers `pmax_norm=0.670` & `det_norm=0.943`; subtle speckles vs defects confused by `LiteProtoCoPS` feedback. |
| **`capsule`** | `24.41%` | `88.09%` | `54.53` $\to$ `40.63` (`-13.89`) | `0.000` $\to$ **`0.585`** | `0.593` $\to$ **`0.935`** | Normal black/orange seam triggers `pmax_norm=0.585` (`A15 = 0.000`) & `det_norm=0.935`. |
| **`screw`** | `21.75%` | `90.58%` | `41.55` $\to$ `35.56` (`-5.99`) | `0.283` $\to$ **`0.727`** | `0.603` $\to$ **`0.990`** | Thread texture & orientation saturate `det_norm=0.990` and `pmax_norm=0.727`. |
| **`grid`** | `34.07%` | `92.14%` | `57.00` $\to$ `55.25` (`-1.75`) | `0.000` $\to$ `0.020` | `0.503` $\to$ **`0.070`** | Massive negative `det` class-offset (`det_norm=0.070`, `det_anom=0.180`), dropping `image_auroc` from `93.4%` (`A15`) to `78.86%`. |

### Why `ACD-CLIP-Plus` (`A15`) Avoided This Collapse in Those Exact Code Paths
1. **Full Dense Attention & Full-Channel `ConvLoraAdapter` (`adapter.py:293-330`, `adapter_modules.py:46-132`):** Every patch (`1,369` tokens) runs through all 24 ViT blocks and full cross-channel `3x3 + 5x5 + 1x1` Conv-LoRA (`change_x=True`), preserving thin/specular structures (`cable`, `transistor`, `metal_nut`, `screw`) without L12/L16 irreversible pruning or quadrant background smearing.
2. **Width-256 `MLPAdapter` Without Out-of-Distribution `ln_post @ W_0` (`adapter.py:166-177, 336-351`):** `A15` does not force intermediate L8/L16 tokens through Layer-24 `ln_post @ visual.proj`, nor intermediate L4/L8 text through `ln_final @ text_projection` (`adapter.py:727-731`).
3. **Stationary Class-Level Prompt (`soft_prompt.py`, `utils.py:302-391`, `run_h2_clean_factorial.sh:48`):** `A15` uses a stationary class-level `SoftPromptLearner` (`lr=5e-5`), preventing image-conditioned prompt drift (`LiteProtoCoPS`) from amplifying normal object heterogeneity (`cable`, `toothbrush`, `pill`, `capsule`) into `pmax_norm = 0.59–0.92`.
4. **Consistent `7x7, sigma=1.0` Industrial Decoder (`adapter.py:474-482`) & `Adam` Anchored to Converged `E1` (`run_h2_clean_factorial.sh:109`):** `A15` smooths isolated patch spikes consistently on all industrial maps (`7x7`) instead of switching to sharp `3x3` on sparse normal false positives (`w_fine=0.957`), and anchors to a converged `E1` state with normalized global denominator `R_med=23.11` rather than pulling `lora_B` toward `0.0`.

---

# Part II — Quantitative Source EDA, CLIP Token Geometry, Domain Gap & Literature Audit

## 6. Quantitative Source EDA (`VisA` & `MVTec` Stub Verification)

### 6.1 Local `MVTec` Placeholder Verification
Direct inspection of `data/mvtec_ad/` against `ACD-CLIP-Plus/dataset/hub/MVTec.jsonl` (`1,725` rows: `467` normal, `1,258` abnormal; `0` missing files) confirms without exception that the local `MVTec` directory contains synthetic zero-variance stubs:
- **Images:** Every sampled image file is exactly **`1,709` bytes**, constant grayscale value **`128.0`**, with **`std = 0.0`**.
- **Masks:** Every sampled positive mask file is exactly **`492` bytes**, with constant foreground fraction **`0.038017`**.
- **Consequence:** `src/data.py:assert_dataset_non_placeholder()` correctly blocks accidental training or Cross-Industrial Dev (`VisA -> MVTec`) evaluation until real `MVTec AD` is extracted on GPU workers.

### 6.2 `VisA` Full-Dataset Image & Mask Statistics (`N = 2,162`)

#### Dataset Integrity & Mask Encoding
- **Total rows:** `2,162` (`962` normal, `1,200` abnormal) across `12` object/PCB classes (`candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, `macaroni1`, `macaroni2`, `pcb1`, `pcb2`, `pcb3`, `pcb4`, `pipe_fryum`).
- **Native resolutions:** `1500×1000` (`710`), `1404×1070` (`400`), `1562×960` (`201`), `1358×1104` (`201`), `1284×1168` (`200`), `1342×1118` (`150`), `1274×1176` (`150`), `1300×1154` (`150`).
- **Mask encoding:** **`1,200 / 1,200` (`100%`)** anomalous `VisA` masks store non-255 integer labels (`{0, 1, ..., 8}`), confirming that `mask > 0` binarization (`src/data.py`) is non-negotiable (an `== 255` check would yield `0%` foreground).

#### Spatial Scale, Fragmentation, and Shape Geometry (`1,200` Anomalous Masks)

| Metric | Min | p10 | p25 | Median | Mean | p75 | p90 | p95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Lesion Area Ratio (Native)** | `0.0020%` | `0.0285%` | `0.0734%` | `0.1943%` | `0.9988%` | `0.4510%` | `1.6697%` | `2.8958%` | `31.9566%` |
| **Lesion Area Ratio (`518×518` NEAREST)** | `0.0022%` | `0.0286%` | `0.0723%` | `0.1932%` | `0.9987%` | `0.4523%` | `1.6677%` | `2.8903%` | `31.9614%` |
| **Connected Components (8-conn.)** | `1` | `1` | `1` | `1` | `3.56` | `3` | `7` | `13` | `95` |
| **BBox Aspect Ratio (`max/min`)** | `1.00` | `1.05` | `1.16` | `1.45` | `1.97` | `2.04` | `3.16` | `4.60` | `27.77` |
| **Perimeter / Area (`px^-1`)** | `0.0066` | `0.0392` | `0.0764` | `0.1333` | `0.2026` | `0.2290` | `0.4234` | `0.5850` | `1.9423` |
| **Dimensionless `P / sqrt(A)`** | `3.29` | `3.96` | `4.50` | `6.23` | `8.44` | `10.04` | `16.85` | `20.75` | `50.15` |
| **Isoperimetric Compactness ($4\pi A/P^2$)** | `0.005` | `0.044` | `0.125` | `0.324` | `0.382` | `0.620` | `0.801` | `0.887` | `1.000` |

Key tail proportions & `37×37` ViT grid footprint (`14×14 px` per patch at `518×518`):
- **Micro-lesion dominance:** **`83.92%`** of `VisA` lesions occupy `< 1%` of image area, **`76.67%`** occupy `< 0.5%`, and **`31.08%`** occupy `< 0.1%`, while only **`3.08%`** exceed `10%`.
- **Sub-patch regime on `37×37` grid:** **`25.0%`** of `VisA` anomalies have total area smaller than a single ViT patch (`< 1/1369 = 0.0730%`). Using `core_pos >= 0.25` patch foreground threshold, **`14.42%` (`173 / 1,200`)** of anomalous `VisA` images have **zero** `core_pos` patches (`median = 4`, `mean = 16.54`, `any_pos median = 10`). This directly validates the `no_core -> any_pos` fallback in `src/modules/pillar3_training.py:patch_multi_similarity_hard_mining_loss` and proves why `ACD-CLIP`'s `9×9` (`σ=1.5`) blur on the `37×37` grid (`~126×126 px` smoothing support) severely attenuates sub-1% defects.
- **Multi-focal fragmentation:** **`49.0%`** of `VisA` anomalous masks have `>= 2` connected components and **`15.58%`** have `>= 5` components (up to `95`), yielding high perimeter-to-area ratios and non-compact shapes (median compactness `0.324` vs `1.0` for a disk).

#### Intensity, Contrast, Edge Gradients, and Color Saturation (`N = 2,162` & `N_anom = 1,200`)

| Metric | p05 | p10 | p25 | Median | Mean | p75 | p90 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Global Luminance Mean `[0..255]`** | `30.99` | `46.54` | `66.24` | `92.97` | `87.70` | `106.86` | `128.61` | `131.34` |
| **Global RMS Contrast ($\sigma_Y/\mu_Y$)** | `0.298` | `0.323` | `0.357` | `0.479` | `0.637` | `0.919` | `1.112` | `1.293` |
| **HSV Saturation Mean `[0..1]`** | `0.080` | `0.137` | `0.191` | `0.386` | `0.388` | `0.605` | `0.649` | `0.739` |
| **RGB Channel Spread `max(|R-G|,|G-B|,|R-B|)`** | `9.88` | `12.65` | `14.16` | `31.51` | `41.36` | `66.57` | `79.07` | `87.20` |
| **Anom `|mu_fg - mu_bg|` Luminance Delta** | `12.12` | `21.42` | `48.13` | `88.01` | `82.20` | `114.57` | `135.30` | `148.30` |
| **Anom Signed `mu_fg - mu_bg` Delta** | `-22.79` | `+3.30` | `+43.71` | `+88.01` | `+76.84` | `+114.57` | `+135.30` | `+148.30` |
| **Local 15px-Ring Michelson Contrast** | `0.009` | `0.018` | `0.044` | `0.100` | `0.146` | `0.212` | `0.330` | `0.409` |
| **Sobel Edge Gradient Inside Lesion** | `0.067` | `0.096` | `0.142` | `0.241` | `0.284` | `0.392` | `0.546` | `0.621` |
| **Sobel Edge Gradient Outside Lesion** | `0.049` | `0.054` | `0.067` | `0.112` | `0.147` | `0.215` | `0.270` | `0.334` |
| **Gradient Ratio (`Inside / Outside`)** | `0.41×` | `0.74×` | `1.24×` | `1.95×` | `2.59×` | `3.34×` | `5.12×` | `6.37×` |

Per-class heterogeneity within `VisA`:
- **Grayscale-like / low-saturation classes:** `pcb1` (`sat=0.080`, `chroma=13.18`), `pcb2` (`sat=0.146`, `chroma=19.37`), `pcb4` (`sat=0.187`, `chroma=14.84`), `pipe_fryum` (`sat=0.218`, `chroma=9.75`).
- **Vivid high-saturation classes:** `macaroni2` (`sat=0.738`, `chroma=87.41`, `area_med=0.047%`), `macaroni1` (`sat=0.614`, `chroma=62.58`, `area_med=0.052%`), `pcb3` (`sat=0.616`, `chroma=74.89`), `candle` (`sat=0.589`, `n_cc=7.14`).
- **Strong positive polarity & edge contrast:** `> 90%` of `VisA` defects have positive global `mu_fg - mu_bg` (bright object/defect on dark tray/conveyor, median `+88.01` gray levels) and **`1.95×` median (`2.59×` mean)** higher Sobel gradient inside the defect than outside.

### 6.3 Frozen CLIP `ViT-L/14@336px` (`518×518`) Token Geometry on `VisA` (`N = 36` Stratified)

#### Layer-Wise Patch $L_2$ Norm & Sink Emergence (`Layers 4, 8, 12, 16, 20, 24`)

| Layer | Patch $L_2$ Norm Median (p10 / p90 / Max) | `max/med` Ratio Median (Max) | Raw `>=4.5×` Spikes / Img Mean (Max) | Detected Sinks / Img (`cap=8`) Mean (Max) | Sink Location (`Border / Corner / Interior`) | GT Overlap / 1-Hop |
|---:|---|---:|---:|---:|---|---|
| **4** | `8.41` (`7.53 / 9.66 / 11.32`) | `1.22×` (`1.50×`) | `0.00` (`0`) | `0.00` (`0`) | `0 / 0 / 0` | `0 / 0` |
| **8** | `8.85` (`8.33 / 9.57 / 12.38`) | `1.30×` (`1.41×`) | `0.00` (`0`) | `0.00` (`0`) | `0 / 0 / 0` | `0 / 0` |
| **12** | `6.60` (`5.43 / 7.76 / 110.72`) | `14.25×` (`17.43×`) | `5.47` (`8`) | `5.44` (`8`) | `0 / 0 / 196` | `0 / 0` |
| **16** | `6.59` (`5.84 / 8.61 / 240.36`) | `33.21×` (`37.59×`) | **`7.61` (`12`)** | `7.03` (`8`) | `0 / 0 / 253` | `0 / 0` |
| **20** | `15.36` (`10.79 / 20.20 / 242.09`) | `14.20×` (`18.39×`) | `6.83` (`9`) | `6.61` (`8`) | `0 / 0 / 238` | `0 / 0` |
| **24** | `34.73` (`18.13 / 51.60 / 242.86`) | `6.16×` (`10.32×`) | `4.14` (`8`) | `4.03` (`8`) | `0 / 0 / 145` | `0 / 0` |

Three decisive empirical findings emerge from the layer sweep:
1. **Phase Transition Between Layer 8 and Layer 12:** Sinks do not exist in Layers 1–8 (`max/med <= 1.50×`), emerge abruptly by Layer 12 (`max/med = 14.25×`), peak in contrast at **Layer 16** (`max/med = 33.21×`, max `240.36`), and become partially masked at Layer 24 because background token norms inflate from `6.59` to `34.73` (`p90 = 51.60`), compressing `max/med` down to `6.16×` (`min = 4.67×`). This proves why **cumulative persistence tracking** from Layers 12–16 into Layer 24 (`src/model.py:668-704`) is necessary, rather than relying solely on Layer 24 norm ratios.
2. **Edge Case on `max_sinks = 8`:** At Layer 16, raw `>= 4.5×` isolated spikes reach `9–12` tokens per image (`p90 = 9.5`, `p95 = 10.25`, `max = 12`), exceeding `SINK_MAX_COUNT = 8` on `>10%` of images (`1–4` unmasked residual spikes).
3. **100% Interior & Zero Defect Overlap on `VisA`:** Across all `832` detected sink instances (L12–L24), `100%` sit in interior background patches (`0` border, `0` corner) and `0` overlap GT defects or 1-hop defect neighbors.

#### 3×3 Neighbor Disambiguation (Layers 12, 16, 24 Pooled)

| Patch Group (`n`) | `norm / mean(3×3 nbr norm)` Median (Mean / Min / Max) | `cos(token, 3×3 nbrs)` Median (Mean / p05 / p95) |
|---|---|---|
| **Detected Sinks (`n=594`)** | **`8.57×`** (`12.46×` / `1.89×` / `38.27×`) | **`0.100`** (`0.120` / `-0.127` / `0.415`) |
| **All GT Defects (`n=1,479`)** | `1.005×` (`1.006×` / `0.504×` / `2.503×`) | `0.550` (`0.542` / `0.330` / `0.720`) |
| **Tiny GT Defects `<=14` patches (`n=378`)** | **`1.023×`** (`1.030×` / `0.569×` / **`1.789×`**) | **`0.511`** (`0.510` / `0.303` / `0.711`) |
| **Normal Interior (`n=180`)** | `0.992×` (`0.973×` / `0.229×` / `1.735×`) | `0.554` (`0.568` / `0.330` / `0.839`) |

On `VisA`, the codebase's `neighbor_ratio_threshold = 1.8` cleanly separates 100% of sinks (`min = 1.89×`) from 100% of tiny `<= 1%` defects (`max = 1.789×`), and sinks exhibit near-orthogonal cosine similarity to their `3×3` neighbors (`0.100` vs `0.511–0.554` for real image patches).

#### Proposition 2 Background Dispersion ($\epsilon_{\text{bg}}$) & Pre-LN Jensen Gap (`Layers 12 & 16`)

| Layer & Clustering | `pre_ln1` BG RMS | `post_ln1` BG RMS | `post_ln1` Key Head RMS (`p90`) | Pre-LN Jensen Gap $\|\operatorname{ln\_1}(\bar{x}) - \overline{\operatorname{ln\_1}(x)}\|_2$ |
|---|---:|---:|---:|---:|
| **L12 — 1 Global BG Cluster** | `5.87` | `32.79` | `6.44` (`8.17`) | `16.72` |
| **L12 — 4 Quadrant Clusters** | `5.73` (`-2.4%`) | `31.54` (`-3.8%`) | `6.09` (`-5.5%`) | `16.74` |
| **L16 — 1 Global BG Cluster** | `6.15` | `35.77` | `6.28` (`8.07`) | `19.49` |
| **L16 — 4 Quadrant Clusters** | `6.09` (`-1.0%`) | `35.43` (`-0.9%`) | `6.20` (`-1.2%`) | `19.11` |

Two critical insights for Proposition 2:
- **Non-negligible empirical $\epsilon_{\text{bg}}$ and large Pre-LN Jensen gap:** Because LayerNorm maps vectors onto a sphere of radius $\approx \sqrt{1024} \cdot \|\gamma\|$, averaging tokens *before* `ln_1` creates a `16.7–19.5` $L_2$ Jensen discrepancy, and post-`ln_1` key dispersion per head is `6.1–6.4` (`p90 ~ 8.1`). Thus, the exponential worst-case bound $2(e^{\|q_h\|_2 \epsilon_{\text{bg}}} - 1)$ in Proposition 2 is **qualitative/asymptotic** around $\epsilon_{\text{bg}}=0$, not a tight numerical bound on heterogeneous scenes; practical fidelity relies on retaining the `35%–60%` highest-variance patches (`compute_prop2_variance_scores`) and `propagate_merged_bg_delta`.
- **Weakness of static 4-quadrant BG clustering:** Dividing `VisA` into 4 fixed spatial quadrants cuts $\epsilon_{\text{bg}}$ by only `1.2%–5.5%` because industrial objects span quadrants and object/background boundaries do not align with quadrant axes.

#### Frozen CLIP Patch-Text Margin Alignment ($\cos(v, t_{\text{anom}}) - \cos(v, t_{\text{norm}})$)

| Visual Stage / Text Stage | Background Margin Mean (Median) | GT Foreground Defect Margin Mean (Median) | Polarity |
|---:|---:|---:|---|
| **V8 / T4** | `-0.0173` (`-0.0169`) | `-0.0145` (`-0.0150`) | `+0.0028` (weak, negative) |
| **V16 / T8** | `-0.0161` (`-0.0145`) | **`-0.0292`** (`-0.0268`) | **`-0.0131` (INVERTED)** |
| **V24 / T12** | `-0.0073` (`-0.0081`) | **`-0.0178`** (`-0.0156`) | **`-0.0105` (INVERTED)** |

Frozen CLIP `ViT-L/14@336px` exhibits **foreground–background anomaly inversion** at Layers 16 and 24 on `VisA` (defective patches score *lower* anomaly-minus-normal cosine than background patches), directly confirming CLIP-Surgery / AnomalyCLIP / AA-CLIP observations and explaining why Stage-1 prototype extraction (`Lite-ProtoCoPS` at Layer 16) **requires** `freeze_epochs=3` (`alpha=0.0`) warmup while `DWRepConvLoRA` + `CLIPAnchoredLowRankHead` un-invert the visual manifold.

---

## 7. Medical Imaging Physics & The Industrial-to-Medical Domain Gap

Combining our direct `VisA` EDA with medical imaging physics and peer-reviewed literature across **CT**, **MRI**, **OCT**, and **Endoscopy** reveals five structural domain shifts that govern source-only (`VisA` / `MVTec`) $\to$ target medical transfer:

### 7.1 Modality Physics Profile
1. **Computed Tomography (CT):** Quantitative Hounsfield Units ($\text{HU} \in [-1000, +3000]$, water $=0$, air $=-1000$) compressed via narrow **window/level** transforms into 8-bit PNGs. Soft-tissue focal lesions (e.g., hepatic tumors) frequently differ from surrounding parenchyma by only `10–40 HU` (`~4–16` gray levels after soft-tissue windowing, i.e., **local Michelson contrast `< 0.03–0.06`**, `3–5×` lower than `VisA`'s `0.146` mean), with diffuse infiltrative borders (low edge gradient) and small focal footprint (`< 1%` area).
2. **Magnetic Resonance Imaging (MRI):** Arbitrary, non-standardized scanner/sequence intensity scales across `T1`, `T2`, and `FLAIR`, overlaid with smooth multiplicative **bias field inhomogeneity** (coil sensitivity shading across `1.5T`/`3T` scanners) and anisotropic slice correlation across 2D slices sampled from 3D volumes. A global brightness/mean shift or smooth shading gradient can exceed the local tumor-to-parenchyma delta.
3. **Optical Coherence Tomography (OCT):** Strict **layered anatomical prior** (horizontal tissue strata with vertical depth attenuation) corrupted by **multiplicative coherent speckle noise** (high local spatial gradient inside *healthy* tissue, inverting `VisA`'s `grad_ratio_in_out = 2.59×` heuristic!) and wide-area fluid/drusen pathology (`~5–20%` frame area) with both hyper-reflective and hypo-reflective anomalies.
4. **Endoscopy:** Natural RGB endoscopic video frames exhibiting **saturated specular mucosal reflections** (bright point-like glares that mimic high-gradient/high-contrast industrial defects), vascular & haustral fold clutter, illumination falloff with scope depth, and **extreme scale variation** from tiny flat sessile polyps (`< 1%`) to huge protruding polyps (`15–35%+` area).

### 7.2 Five-Axis Industrial $\to$ Medical Domain Gap Synthesis

| Domain Axis | Industrial Source (`VisA`, Measured) | Medical Target (CT / MRI / OCT / Endoscopy Physics) | Direct Architectural & Training Consequence |
|---|---|---|---|
| **(a) Anomaly Definition** | Structural/manufacturing surface defect on discrete manufactured parts (scratches, chips, missing solder, foreign specks); sharp semantic break from object texture. | Physiological/pathological tissue deviation (edema, infiltration, neovascular fluid, mucosal polyp) sharing tissue spectrum with healthy organ; normal anatomy itself is highly structured. | Prompt semantics cannot rely on object-specific nouns (`"scan"` is uninformative); visual-text adapters must avoid overfitting to industrial `"scratch/crack"` textures. |
| **(b) FG–BG Contrast & SNR** | High luminance delta (`median=88.0/255`), mostly positive (`+88.0`), sharp lesion edges (`grad_in / grad_out = 1.95×` median). | Low soft-tissue contrast (CT/MRI `10–40 HU` or bias-shaded), bidirectional polarity (hypo- vs hyper-intense/reflective), multiplicative OCT speckle (`high BG gradient`), specular glares in Endoscopy. | High-gradient / high-contrast shortcuts learned on `VisA` false-alarm on OCT speckle, MRI coil shading, and Endoscopy specular highlights; soft-tissue CT/MRI tumors risk under-activation. |
| **(c) Spatial Scale & Aspect Ratio** | Heavily micro-lesion skewed (`83.9% < 1%`, `median=0.194%`, `25% < 1 patch`), `49%` multi-component, high perimeter/area (`0.133 px^-1`). | **Bimodal scale across modalities:** focal CT/MRI tumors (`< 1–4%`) coexist with broad OCT fluid/layer detachment and Endoscopy polyps (`7–30%+`). | Fixed coarse `9×9` smoothing (`ACD-CLIP`) destroys focal CT/micro-lesions; fixed `3×3` without coarse suppression leaves background noise on broad OCT/Endoscopy maps; **scale-adaptive decoding** (`w_fine`) is essential. |
| **(d) Spatial Priors & Backgrounds** | Object-centric pose on uniform dark tray/conveyor (`bg_lum` low, `global Michelson=0.976`), `0` border sinks. | Repetitive organ/layered geometry (bilateral cerebral symmetry, rounded hepatic parenchyma, horizontal OCT strata, tubular mucosal lumen) + large uniform black borders in CT/MRI/OCT. | Static 4-quadrant BG clustering ignores anatomical symmetry/layering; black margins in CT/MRI/OCT can shift `GAP` and trigger `> 8` ViT sink tokens (`max_sinks=8` overflow risk). |
| **(e) Modality & Pretraining Bias** | Natural-light RGB cameras (`sat=0.39`, `0.08–0.74`); strong alignment with CLIP web-image pretraining. | Achromatic radiological slices (CT/MRI/OCT replicated to RGB) or non-standard clinical illumination (Endoscopy); severe OOD shift from CLIP's web-image prior. | Heavy fine-tuning (`14.1M` unanchored params) causes catastrophic forgetting of CLIP representations; `Zero-Origin` anchoring & low-rank CLIP-anchored heads preserve cross-modal smoothness. |

---

## 8. Systematic Literature & Codebase Comparative Research

### 8.1 Evolution of Local Baselines vs `nextgen_acd_clip` (Exact Parameter Audit)

Computed directly against frozen `ViT-L/14@336px`:

| Architecture | `visual adapter` (`Conv-LoRA` / `DW`) | `Seg + Det` Heads + LNs | `DFG / Gateway / Scan` | `Text Adapter / Align / Prompt` | `Decoder` | **Total Trainable Params** | Reduction vs `ACD-CLIP++` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Original `ACD-CLIP` (`N=4`, MLP DFG)** (`cockmake/ACD-CLIP`, ICASSP 2026) | `8,685,568` (`Conv-LoRA` + `1×1` `fusion_conv`) | `3,690,496` (`2×4` MLPs + LNs) | `795,680` (`vision_text_gate`) | `107,520` (`TextLoraAdapter`) | `0` (`9×9` blur) | **`13,283,360` (`13.28M`)** | `1.06×` |
| **Original `ACD-CLIP` (`N=3`, MLP DFG)** | `6,514,176` | `2,767,872` | `595,218` | `80,640` | `0` | **`9,960,978` (`9.96M`)** | `1.42×` |
| **`ACD-CLIP++` (`A15`, `N=3`)** (`ACD-CLIP-Plus`) | `6,514,176` | `2,767,872` | `4,730,127` (`Q/K 1.18M` + `4-dir scan 3.55M`) | `86,784` (`TextLoRA + SoftPrompt`) | `0` | **`14,102,031` (`14.10M`)** | `1.00×` |
| **`nextgen_acd_clip` (`SparseSub-ProtoCoPS`, `N=3`)** | **`103,152`** (`DWRepConvLoRA` + `m_i_w`) | **`353,670`** (`CLIPAnchored` + LNs) | **`426,255`** (`Compact Q/K + QueryDCS`) | **`127,600`** (`StageTextAlign 78.3k` + `LiteProtoCoPS 49.3k`) | `2` | **`1,010,679` (`1.011M`)** | **`13.95×`** (`13.14×` vs orig `N=4`) |

Key architectural flaws resolved from `ACD-CLIP` (`2685a66`) and `ACD-CLIP-Plus` (`A15`):
1. **Per-target oracle epoch selection (`test.py#L122-131`):** `ACD-CLIP` picks different `(N, epoch)` checkpoints per target dataset, violating true zero-shot discipline. `nextgen_acd_clip` locks `E*` solely on Cross-Industrial Dev (`VisA -> MVTec`).
2. **Coarse `9×9` (`σ=1.5`) grid blur:** On `37×37` tokens, `9×9` spans `~126×126 px`, erasing sub-1% defects (`83.9%` of `VisA` and focal CT lesions).
3. **Dense token compute (`1,370` tokens × 24 blocks) & 4-view TTA latency:** `ACD-CLIP++` 4-view TTA quadruples inference cost, whereas `nextgen_acd_clip` prunes `65%` of Layer 17–24 tokens and distills 4-view dense TTA into a 1-view sparse student.
4. **Static `"scan"` text prompt bottleneck:** `ACD-CLIP` and `ACD-CLIP++` encode `"scan"` once per modality with zero image conditioning at test time.

### 8.2 Comparative Evaluation of Recent Literature (2023–2026)

Every technique family below is evaluated against: **(i) Industrial $\to$ Medical Domain Gap**, **(ii) Parameter Budget (`<= 1.2M`, `<< 14.1M`)**, **(iii) `frozen_plan.md` Invariants (`0` test-time Text Encoder calls, `<1e-5` FP32 folding, `<10 MB` ckpt, `benchmark_exact`)**, and **(iv) Failure Modes & Edge Cases**.

#### A. ViT Attention Sinks & Registers
- **Darcet et al., *Vision Transformers Need Registers* (ICLR 2024):** Identified `~2%` high-norm outlier tokens in large ViTs (OpenCLIP/DINOv2) acting as global scratchpads in low-information background regions, corrupting dense maps. Adding learnable registers requires pretraining from scratch (infeasible for frozen OpenAI CLIP).
- **Training-Free / Test-Time Registers (*Vision Transformers Don't Need Trained Registers*, Jiang et al., 2024/2025):** Shifts sink-inducing neuron activations into an appended untrained test-time token. *Tradeoff:* Requires calibrating neuron interventions per backbone/layer and adds an extra token without guaranteed zero leakage in downstream 2D `Conv` layers.
- **`nextgen_acd_clip` Sink Isolation (`identify_norm_sink_tokens` + `inpaint_sink_tokens_3x3` + `sink_excluded_gap_det_pool`):** Keeps sinks *inside* ViT global attention (preserving scratchpad capacity) while enforcing `0.0` direct leakage into `DWRepConvLoRA`, `Seg`/`Det` heads, `Lite-ProtoCoPS`, and `QuerySubspaceDCS`. **Budget:** `0` params, `< 10 MB` invariant preserved.
  - **Failure Modes / Edge Cases:**
    1. *`max_sinks = 8` overflow:* VisA EDA showed up to `12` raw `>=4.5×` spikes at Layer 16 (`p90=9.5`); medical images with large uniform black margins (CT/MRI/OCT) may exceed `8` sinks, leaking `1–4` unmasked high-norm tokens into `DWRepConvLoRA` and `carry_grid`.
    2. *Adjacent 2-patch sink pairs:* Because `neighbor_ratio_threshold = 1.8` compares against the `3×3` neighbor mean, two adjacent sinks raise each other's neighbor mean (`nbr_mean`), potentially evading `1.8×` detection.
    3. *Specular Endoscopy glare vs sink:* A 1-patch bright specular highlight on mucosal tissue is a real visual feature, not a ViT register; if it happens to trigger `4.5×` + `1.8×` without reaching `risk_veto_threshold = 0.72`, it would be inpainted away (though `risk_veto` mitigates true high-risk anomalies).

#### B. CLIP Dense Localization & Surgical/Geometry-Preserving Adaptation
- **MaskCLIP (ECCV 2022) & CLIP-Surgery (2023):** Training-free `V-V` self-attention fixes CLIP's inverted localization (`fg_margin < bg_margin` observed in our VisA EDA at L16/L24). *Gap:* Purely training-free `V-V` lacks multi-scale local defect boundaries and underperforms learned adapters on fine medical/industrial lesions.
- **AnomalyCLIP (ICLR 2024):** Object-agnostic prompt embeddings + DPAM (`V-V` in late layers). *Gap:* Static prompts ignore image modality/appearance; dense 1,370-token compute; `V-V` alone lacks multi-scale convolutional bias.
- **AdaCLIP (ECCV 2024):** Hybrid static + dynamic per-image prompts injected inside transformer layers. *Gap:* Requires re-running transformer/text blocks per image (`violates 0 test-time Text Encoder calls` if text-side) and dense tokens.
- **AA-CLIP (CVPR 2025) & AF-CLIP (ACM MM 2025):** Two-stage anomaly-aware anchor disentanglement + linear residual visual adapters (`AA-CLIP`), or multi-scale spatial aggregation + generic state prompts (`AF-CLIP`). *Gap:* Static text anchors after training; dense token processing; no scale-adaptive decoder.
- **FE-CLIP (ICCV 2025):** Frequency-enhanced DCT adapters. *Domain Fit & Risk:* Helpful for periodic industrial textures (`grid`, `fabric`), **risky under Medical shift** because OCT multiplicative speckle noise and CT reconstruction kernels inject high-frequency energy throughout *healthy* background tissue!
- **WinCLIP (CVPR 2023) & MuSc / MuSc-V2 (ICLR 2024 / 2025):** Window/patch scoring (`WinCLIP`) or batch mutual scoring across unlabeled test sets (`MuSc`). *Gap:* `MuSc` violates single-image streaming ZSAD (`requires batch of unlabeled target images`, leaks test-cohort statistics, and fails on lesion-only Endoscopy cohorts with `0` normal frames!).
- **CoOp / CoCoOp (IJCV/CVPR 2022) & CoPS (CVPR 2026 Findings):** `CoPS` synthesizes image-conditioned prompts via `C×C` cross-attention + VAE in token-embedding space and **re-runs the 12-layer CLIP Text Transformer per test image** (violates `frozen_plan.md`'s `0 test-time Text Encoder calls` invariant and adds heavy latency/params).
- **`Lite-ProtoCoPS` (`nextgen_acd_clip`, `49,264` params):** Post-encoder `768`-dim conditional prototype residual from sink-free Stage-1 Layer-16 prototypes + `L_kg, L_k` dual-space anchoring. Fits `<=1.2M` & `0` Text Encoder calls.
  - **Failure Modes / Edge Cases (see also Part I Section 3.1):**
    1. *Layer-16 inversion & `c_anom` dead-zone:* If Stage-1 adapted features fail to raise `anom_confidence > 0.50` on low-contrast CT/MRI tumors, `c_anom = clamp((conf - 0.5)/0.3, 0, 1) == 0`, silencing the abnormal residual. Conversely, as proven in Part I Section 3.1 & 5, under industrial or medical domain shift (`cable`, `toothbrush`, OCT speckle, Endoscopy glare), `anom_confidence > 0.50` triggers on **normal** images, pulling the abnormal prototype toward artifacts rather than pathology.
    2. *Domain-shift of `normal_proto`:* Since `normal_proto` is *always* active (`delta_norm` has no confidence gate), noisy `Layer-16` visual background in OOD scans drifts `T_norm` away from `T_0` (`L_kg, L_k` + `alpha <= 0.20` did not prevent `VisA -> MVTec` `det_norm` drift).
- **KeepAD (2026) & ToMe (ICLR 2023 Oral) vs `Sink-Safe Pruning + Carry-Forward`:** `KeepAD` trains extra `W_q, W_k` selectors and drops pruned tokens; `ToMe` adds `+log s` proportional attention for global classification without dense grid recovery. `nextgen_acd_clip` combines 0-param Prop-2 `d_glob` + Stage-1 risk, `+log(N_merged)` in FP32, and `Carry-Forward 37×37` grid.
  - **Failure Modes / Edge Cases (see also Part I Section 1.1):**
    1. *Static 4-quadrant BG clustering & Pre-LN Jensen gap:* Our VisA EDA measured a `16.7–19.5` Jensen gap across `ln_1` (`1.98x` norm inflation in `techlead_review_gemini.md:158`) and only `1.2%–5.5%` $\epsilon_{\text{bg}}$ reduction from 4 quadrants. In medical scans with **bilateral/radial organ structure** (neurological MRI, abdominal CT) or **large black scan margins + bright central anatomy**, a quadrant mixing black border (`I=0`) and bright parenchyma (`I=180`) has huge intra-quadrant $\epsilon_{\text{bg}}$. Intensity/feature-similarity BG clustering (e.g., 2–4 intensity/cosine clusters or post-`ln_1` delta) is much more aligned with medical anatomy than fixed geometric quadrants, *provided* it respects FP32 Prop. 2 exactness.
    2. *Small-defect pruning at Layer 12:* At Layer 12, pruning uses purely unsupervised `compute_prop2_variance_scores` (`d_glob`, before Stage-1 `Lite-ProtoCoPS` risk at L16). A very faint, low-contrast soft-tissue CT tumor that resembles normal parenchyma in frozen/early features could have low `d_glob` and get pruned at L12 (`40%` dropped), freezing its `carry_grid` representation from L12 onward! Keeping `k1 = 0.60` + `6×6` anchor grid (`coverage_stride=6`) mitigates but does not eliminate faint-lesion drop risk.

#### C. Parameter-Efficient Adapters (`LoRA`, `DoRA`, `RepAdapter`, `Conv-LoRA`)
- **Rank vs Nonlinearity Tradeoff:** Pure linear `LoRA` (`r=16`) cannot match nonlinear boundary transformations without inflating rank; `DoRA` decomposes magnitude & direction (`~+d` params, zero extra eval latency when folded, strong directional preservation on ViT). `Conv-LoRA` (ICLR 2024) & `ACD-CLIP` inject `3×3`/`5×5` convolutions in the bottleneck, but dense `Conv2d` + `1×1` `fusion_conv` costs `6.51M–8.69M` params (`64–84%` of total budget) and risks overfitting to source `VisA` edge sharpness (`grad_in/out = 1.95×`).
- **`DWRepConvLoRA` (`103,152` params) + `CLIPAnchoredLowRankHead` (`344,454` params):** Structural `3×3 || 5×5 || id -> 1 DW 5×5` folding (`<1e-5` FP32 parity) + nonlinear `LeakyReLU(LN(h@A))@B` anchored to frozen `ln_post + visual.proj` (`base_gate`).
  - **Failure Modes / Edge Cases (see also Part I Section 2.1):**
    1. *`CLIPAnchoredLowRankHead` partial folding (`nonlinear=True`):* In `src/modules/clip_anchored_heads.py`, when `nonlinear=True`, `W_0 * base_gate` and `B * scale` fold, but `lat_ln` + `LeakyReLU` prevent folding into a *single* `1024×768` matmul (unlike `nonlinear=False`). As shown in Part I Section 2.1, `lat_ln` also normalizes normal patches to unit scale $\sqrt{32}$ and `base_gate < 1.0` amplifies $\Delta_0(h)$ by `4x` under `LN_768`.
    2. *`DWRepConvLoRA` at `37×37` with `5×5` kernel:* A `5×5` receptive field on `37×37` spans `70×70 px` (`~13.5%` of image width), aligning with micro-lesions (`VisA`, focal CT) and medium lesions, though depthwise `groups=16` lacks `A15`'s cross-channel spatial mixing (`8x16` conv).

#### D. Extreme-Imbalance Losses, Ranking & Calibration under Domain Shift
- **Focal + Binary Dice (`ACD-CLIP` & `nextgen_acd_clip`):** Focal ($\gamma=2$) downweights easy background; Dice handles global region overlap. *Limitation under Medical shift & normal images:* Dice has high gradient variance on sub-1% lesions (`14.4%` of `VisA` has `0` core patches; focal CT lesions `< 1%`), yields near-zero gradient (`5.55e-9`) on normal `518×518` images, and tends toward overconfident probabilities (hurting **ECE**).
- **Focal Tversky Loss (FTL) & Lovász-Softmax:** Tversky ($\alpha < \beta$) boosts recall on tiny lesions; Lovász optimizes IoU surrogate. *Risk:* In zero-shot transfer from `VisA` (`high SNR`) to low-SNR medical targets (CT/MRI/OCT speckle), aggressive FN weighting ($\beta > \alpha$) inflates false positives on normal scans (`Image AP` & `PRO@0.30` collapse).
- **Boundary Loss (Kervadec et al., MIDL 2019):** Euclidean distance transform weights contour accuracy. *Risk:* Assumes clean, sharp single-contour boundaries; fails on fragmented `VisA` defects (`49% >= 2` CCs, up to `95`) and diffuse infiltrative medical tumors.
- **Boundary-Buffered Patch Multi-Similarity Hard-Mining + Non-Saturating Top-5% BG Suppression (`hpa_dsr_lambda=0.15` in `nextgen_acd_clip`):**
  - Rescues sub-patch lesions (`no_core -> any_pos` fallback for the `14.42%` sub-25% `VisA` images) and pairs with top-5% BG suppression.
  - **Failure Modes / Edge Cases (see Part I Section 4.1):** Operating on `37×37` with `3×3` `dilated_pos` creates a `~42px` zero-gradient boundary ring (`G4_hpa_near_boundary_grad = 0.0`), `l_neg` anchors to fixed `0.50` instead of `pos_scores`, and `bg_floor_norm=0.08` / `bg_floor_anom=0.15` caps suppression compared to `A15`'s `518×518` `hard_background.mean() -> 0.0`.
- **Scale-Adaptive Dual-Kernel Decoder (`3×3, σ=0.6` || `7×7, σ=1.0` Ind / `9×9, σ=1.5` Med):**
  - Directly addresses the bimodal scale gap (`VisA` / focal CT `<1%` vs broad OCT / Endoscopy `10–30%`).
  - **Failure Modes / Edge Cases (see Part I Section 1.1):**
    1. *Domain flag coupling & dead training gradients:* `blur_in_train=False` leaves `gate_raw_scale` and `gate_bias` with `grad=None` during training and creates a train/eval mismatch; `forward()` also switches coarse kernel `(7, 1.0) -> (9, 1.5)` via `domain == "Medical"`.
    2. *Pure normal noisy maps (`has_pos == False` -> `a_hat = 0.50` vs sparse FP `w_fine = 0.957`):* When a normal scan has *only* isolated specular/speckle spikes (`> med + 2.5*MAD`) or sparse false-positive clusters (`2×2` on `cable`/`toothbrush`), `a_hat = q_sum^2 / (N * q_sq_sum)` becomes tiny (`0.0029 < 0.03`), yielding `w_fine = 0.9567`: the decoder selects the **fine `3×3`** kernel instead of coarse `7×7`/`9×9` smoothing — *amplifying* isolated false-positive peaks on normal scans!

### 8.3 High-Priority Domain-Gap Risks & Hypotheses for Architecture / Training Review

1. **Sink Capacity & Adjacent-Sink Blindspot:** `VisA` already reaches `12` raw `>=4.5×` spikes at Layer 16 (`> max_sinks=8`), and uniform black scan borders in CT/MRI/OCT may trigger even more; additionally, adjacent 2-patch sink pairs evade `neighbor_ratio=1.8`, while `nbr_3rd` breaks corners and 1D industrial lines.
2. **Unsupervised Layer-12 Pruning vs Low-Contrast Focal Medical Lesions:** Layer-12 pruning relies solely on `d_glob` (cosine distance to mean non-sink token). Low-contrast soft-tissue tumors (`10–40 HU` in CT) and subtle MVTec defects have weak early feature separation and risk getting pruned into `carry_grid` at Layer 12 before Layer-16 runs.
3. **Static 4-Quadrant Background Clustering vs Anatomical Borders & Heterogeneous Industrial Parts:** VisA EDA shows 4 quadrants cut $\epsilon_{\text{bg}}$ by only `1.2%–5.5%` with a `16.7–19.5` Pre-LN Jensen gap (`1.98x` norm inflation); on medical scans with dark margins + central anatomy (or multi-part industrial objects), geometric quadrants mix heterogeneous intensities.
4. **Pure-Image `w_fine` Inversion on Isolated Noise Spikes & Dead Decoder Training:** In `compute_w_fine`, a single isolated false-positive peak (MVTec normal textures, OCT speckle, or Endoscopy specular glare) produces small effective area `a_hat -> w_fine = 0.957`, selecting `3×3` instead of coarse smoothing and hurting normal-image `pmax` / `PRO`, compounded by `blur_in_train=False`.
5. **Image-Space Augmentation Mismatch (`src/data.py`):** `ZSADSourceTrainDataset` applies heavy `ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5)` + `RandomRotation(30°)` + `VFlip`. On `VisA` (`sat=0.39`), color jitter helps invariance, yet neither simulates **multiplicative speckle (OCT)**, **smooth low-frequency bias field (MRI)**, **window/level gamma compression (CT)**, or **specular highlights (Endoscopy)** — and `VFlip` breaks strict horizontal tissue-layer orientation in OCT if features overfit to flip-invariant layers (though 4-view TTA distillation aligns with flips).

### 8.4 Key Literature References
- **Ma et al. (2026):** *ACD-CLIP: Decoupling Representation and Dynamic Fusion for Zero-Shot Anomaly Detection*, arXiv:2508.07819v6 (ICASSP 2026).
- **Darcet et al. (2024):** *Vision Transformers Need Registers*, arXiv:2309.16588v2 (ICLR 2024).
- **Jiang et al. (2024/2025):** *Vision Transformers Don't Need Trained Registers* (Training-Free Test-Time Registers).
- **Bolya et al. (2023):** *Token Merging: Your ViT But Faster*, arXiv:2210.09461v3 (ICLR 2023 Oral).
- **Zhou et al. (2024):** *AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection*, arXiv:2310.18961v12 (ICLR 2024).
- **Cao et al. (2024):** *AdaCLIP: Adapting CLIP with Hybrid Learnable Prompts for Zero-Shot Anomaly Detection*, arXiv:2407.15795v1 (ECCV 2024).
- **Ma et al. (2025):** *AA-CLIP: Enhancing Zero-shot Anomaly Detection via Anomaly-Aware CLIP*, arXiv:2503.06661v1 (CVPR 2025).
- **Fang et al. (2025):** *AF-CLIP: Zero-Shot Anomaly Detection via Anomaly-Focused CLIP Adaptation*, arXiv:2507.19949v1 (ACM MM 2025).
- **Chen et al. (2026):** *CoPS: Conditional Prompt Synthesis for Zero-Shot Anomaly Detection*, arXiv:2508.03447v2 (CVPR 2026 Findings).
- **Hou et al. (2026):** *Keep the Needle, Prune the Haystack: Defect-Preserving Token Pruning for Efficient Zero-Shot Anomaly Detection (KeepAD)*, arXiv:2608.03681v3.
- **Zhong et al. (2024):** *Convolution Meets LoRA: Parameter Efficient Finetuning for Segment Anything Model*, arXiv:2401.17868 (ICLR 2024).
- **Liu et al. (2024):** *DoRA: Weight-Decomposed Low-Rank Adaptation*, ICML 2024.
- **Ding et al. (2021) & Luo et al. (2023):** *RepVGG* (CVPR 2021) & *RepAdapter* (arXiv:2302.08106v2).
- **Li et al. (2023) & Zhou et al. (2022):** *CLIP Surgery* & *MaskCLIP* (ECCV 2022).
- **Li et al. (2024):** *MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images* (ICLR 2024).
- **Abraham & Khan (2019), Berman et al. (2018), Kervadec et al. (2019):** *Focal Tversky Loss*, *Lovász-Softmax* (CVPR 2018), *Boundary Loss* (MIDL 2019).
