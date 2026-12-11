# Formal Mathematical Propositions & Proofs (`SparseSub-ProtoCoPS-ACD-CLIP`)

---

## Proposition 1 — Exact Re-parameterization & Weight-Folding Equivalence

**Statement.** Consider `DWRepConvLoRA` in `eval()` mode with parallel linear depthwise operators $(K^{(3)} \in \mathbb{R}^{r \times 1 \times 3 \times 3}, b^{(3)} \in \mathbb{R}^r)$, $(K^{(5)} \in \mathbb{R}^{r \times 1 \times 5 \times 5}, b^{(5)} \in \mathbb{R}^r)$, and channel-wise identity scaling $\gamma \in \mathbb{R}^r$ placed *before* the SiLU nonlinearity $\sigma(\cdot)$, and consider `CLIPAnchoredLowRankHead` with $W_0 \in \mathbb{R}^{1024 \times 768}$, $A \in \mathbb{R}^{1024 \times r_h}$, $B \in \mathbb{R}^{r_h \times 768}$, scale $s = \alpha / r_h$, and bias-free `FactorizedKeyProj` $(W_{k1}, W_{k2})$. Define:
$$K^{\text{eff}} = \operatorname{Pad}_{3\to 5}(K^{(3)}) + K^{(5)} + \operatorname{Diag}_5(\gamma), \qquad b^{\text{eff}} = b^{(3)} + b^{(5)},$$
$$W_{\text{head}}^{\text{eff}} = W_0 + s (A B), \qquad W_K^{\text{eff}} = W_{k2} W_{k1}.$$
Then in exact arithmetic, for every input tensor $X$, the folded `eval()` forward pass equals the multi-branch forward pass identically; in IEEE-754 FP32 on bounded normalized ViT activations ($\|X\|_\infty = \mathcal{O}(1)$–$\mathcal{O}(10^2)$), $\|y_{\text{folded}} - y_{\text{unfolded}}\|_\infty < 10^{-5}$ (with floating-point rounding scaling linearly with $\|X\|_\infty$). Both folding caches are refreshed automatically via PyTorch `load_state_dict` post-hooks whenever checkpoints are loaded into `.eval()` mode.

**Proof.**
1. *DW-RepConvLoRA:* Zero-padding $K^{(3)}$ by 1 pixel on all four spatial sides embeds a $3\times 3$ cross-correlation into a $5\times 5$ support without changing any output value since padded taps multiply by $0$. Placing $\gamma_c$ at center tap $(2, 2)$ of channel $c$'s $5\times 5$ kernel computes $\gamma_c \cdot Z_{b,c,h,w}$. By linearity of 2D depthwise convolution over $Z = (X W_A) \in \mathbb{R}^{B \times r \times H \times W}$, the sum of parallel convolutions plus residual matches $Z *_{\text{dw}} K^{\text{eff}} + b^{\text{eff}}$ before $\sigma(\cdot)$ and $W_B$.
2. *CLIP-Anchored Head & Factorized Key:* By matrix-multiplication associativity over $H = \operatorname{LN}_{\text{post}}(X)$, $H W_0 + s (H A) B = H (W_0 + s A B)$, and $(T W_{k1}^\top) W_{k2}^\top = T (W_{k2} W_{k1})^\top$.
3. *Empirical Verification (FP32):* Verified in `tests/test_m1_parity.py` and `tests/test_redteam_p0_p1.py` (`eval()->load_state_dict` post-hook) to `< 1e-5` max abs diff. $\blacksquare$

---

## Proposition 2 — Proportional Sink-Safe Softmax Perturbation Bound & FP32 Stability

**Statement.** At a single Transformer attention layer, partition post-`ln_1` keys into kept tokens $\mathcal{K}$ and pruned non-sink background tokens $\mathcal{B}$ with $|\mathcal{B}| = N_{\text{merged}} \ge 1$ and mean post-`ln_1` key $\bar{k}_{\text{bg}} = \frac{1}{N_{\text{merged}}}\sum_{j \in \mathcal{B}} k_j$. Suppose $\|k_j - \bar{k}_{\text{bg}}\|_2 \le \epsilon_{\text{bg}}$ for all $j \in \mathcal{B}$ and let $q_h = q / \sqrt{d_h}$. Let $\alpha_{\text{dense}}^{\text{collapsed}} \in \Delta^{|\mathcal{K}|+1}$ sum the dense background attention weights $\sum_{j \in \mathcal{B}} \alpha_{\text{dense}}(j)$, and let $\alpha_{\text{prop}}$ be the **FP32** Softmax over $[\mathcal{K}, \bar{k}_{\text{bg}}]$ with additive logit bias $+\log(N_{\text{merged}})$ on $\bar{k}_{\text{bg}}$. Then:
1. **Exactness at $\epsilon_{\text{bg}} = 0$:** $\alpha_{\text{prop}} = \alpha_{\text{dense}}^{\text{collapsed}}$ identically for **all** $N_{\text{merged}} \ge 1$ (including under `bfloat16`/`float16` autocast when `QK^T + log N` and `softmax` execute in `float32` via `forward_resblock_fp32_attn`).
2. **Bounded $\epsilon_{\text{bg}}$ Perturbation:** $\|\alpha_{\text{prop}} - \alpha_{\text{dense}}^{\text{collapsed}}\|_1 \le 2\big(e^{\|q_h\|_2 \epsilon_{\text{bg}}} - 1\big) = \mathcal{O}(\|q_h\|_2 \epsilon_{\text{bg}})$, independent of $N_{\text{merged}}$.
3. **Naive Merging Failure:** Without $+\log(N_{\text{merged}})$, for uniform non-zero background mass $p_{\mathcal{B}} \in (0, 1)$, $\|\alpha_{\text{naive}} - \alpha_{\text{dense}}^{\text{collapsed}}\|_1 = \frac{2 p_{\mathcal{B}}(1 - p_{\mathcal{B}})(N_{\text{merged}} - 1)}{N_{\text{merged}}(1 - p_{\mathcal{B}}) + p_{\mathcal{B}}} = \Omega(1)$.

**Scope Qualifications (Important):**
- **Pre-LN Jensen Gap & Value Dispersion:** In actual ViT execution, tokens are averaged *before* `block.ln_1`, which introduces an additional Jensen discrepancy $\|\operatorname{ln\_1}(\bar{x}_{\text{bg}}) - \overline{\operatorname{ln\_1}(x_{\text{bg}})}\|_2$ proportional to orthogonal background variance, and output fidelity also depends on value-vector dispersion $\|v_j - \bar{v}_{\text{bg}}\|_2$. Our architecture supports `n_bg_clusters in {1, 4}` (spatial quadrant background tokens) and `propagate_merged_bg` delta carry-forward as explicit empirical controls.
- **Direct vs. Indirect Sink Leakage:** `Pre-Conv Sink Shield` (zero-masking/inpainting sinks prior to `DWRepConvLoRA`), `inpaint_sink_tokens_3x3(..., renormalize=True)`, `extract_stage1_prototypes`, and `sink_excluded_hybrid_det_pool` enforce exact **`0.0`** *direct* value and gradient leakage from sink slots in spatial conv/head/prompt/det paths. Inside Transformer layers `9..24`, kept sink tokens remain active in global attention (providing the scratchpad capacity documented by Darcet et al., ICLR 2024) unless `mask_sinks_in_sparse_attn=True` is enabled, creating bounded indirect cross-token coupling through kept patches. $\blacksquare$

---

## Proposition 3 — Semantic-Origin Family-Safe Optimization & Frobenius Ball Constraint

**Statement.** Partition adapter parameters $\Theta_{\text{new}}$ ($1,015,494$ total adapter params; `~13.88×` smaller than `ACD-CLIP++`'s $14,102,031$) into semantic families $f \in \mathcal{F}$. Under `ZeroOriginFamilySafeAnchor`:
1. Output residuals (`*.lora_B`, `lite_protocops.out_proj.weight`, `*.direction_logits`, `decoder.gate_bias`) are anchored to **literal `0.0`** (with `DWRepConvLoRA.lora_B = 0` and smooth RMS-bounded `_apply_dw_stage` yielding exact `0.0` Step-0 drift vs. frozen CLIP).
2. Structural CLIP-preserving scalars/norms (`m_i_w.*.i_w`, `*.id_scale`, `*_layer_norms.*.weight`, `decoder.gate_raw_scale`) are anchored to their Step-0 init with **`weight_decay = 0.0`** in AdamW so optimizer decay never fights anchor origins.
3. Unconstrained Kaiming/Xavier input factors (`*.lora_A`, `dw_3x3/5x5`, `vision_text_q/k`, `dcs` linear layers, `lite_protocops` latent projections) are kept **unanchored** to avoid pulling weights toward arbitrary Step-0 random noise.
4. Per-step gradient budgeting enforces $\frac{\|\tilde{g}_{\text{anchor}, f}\|_2}{\|g_{\text{task}, f}\|_2} \le \rho = 0.10$ on active families without requiring a second `.backward()` pass, while optional post-step `project_family_ball` strictly enforces $\|\theta_f - \theta_{f,0}\|_F \le R_f$ across arbitrary optimization horizons.

**Qualification:** Parameter reduction (`~13.9×`) together with explicit Frobenius ball bounds $R_f$ shrinks hypothesis-class covering numbers compared to dense MLP/fusion heads; however, true target generalization on unseen domains also depends on frozen CLIP backbone Lipschitz constants, cross-domain discrepancy $\operatorname{Disc}(\mathcal{D}_{\text{src}}, \mathcal{D}_{\text{tgt}})$, and effective data sample size (including slice/patient clustering in Medical-6), and is therefore established empirically on locked Cross-Industrial Dev and Confirmatory Holdout endpoints rather than claimed solely from dimensional ratio $\sqrt{|\Theta_{\text{new}}| / |\Theta_{\text{old}}|}$. $\blacksquare$
