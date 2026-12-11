# Verified Paper Cards (Phase 1B)

Every paper card below was verified directly against `export.arxiv.org` XML metadata and `arxiv.org/html/<id>` full text (saved in `outputs/literature/verified_arxiv_metadata.json`), plus local source inspection of `code/` (`commit 2685a66`).

---

## 1. ACD-CLIP (Foundation Baseline)
- **Citation:** Ke Ma, Jun Long, Hongxiao Fei, Liujie Hua, Zhen Dai, Yueyi Luo. *"ACD-CLIP: Decoupling Representation and Dynamic Fusion for Zero-Shot Anomaly Detection."* arXiv:2508.07819v6 (4 pages, ICASSP 2026). Official code: `github.com/cockmake/ACD-CLIP` (`upupmake/ACD-CLIP` commit `2685a66`).
- **Access Status:** `full_text_html_verified` + `repo_verified` (`code/` commit `2685a66`).
- **Bibliographic Audit Note:** Often mis-referenced in downstream notes as "Huang et al."; verified author list from arXiv metadata is **Ma et al.**.
- **Core Mechanism:**
  - **Sec 2.1, Eq. (1):** Hierarchical N-group visual/text adaptation with parallel `Conv-LoRA` (`3x3` and `5x5` dense `Conv2d` in rank-8 bottleneck, fused via `1x1` `fusion_conv` of `~6.29M` params across 3 stages).
  - **Sec 2.2:** Dynamic Fusion Gateway (`vision_text_gate`) selecting text stage features conditioned on GAP visual summary.
  - **Repo `2685a66` Implementation Gaps:** `train.py#L116` defaults to `--dataset="VisA"` & `train.py#L125` defaults to `--n_groups=4`; `test.py#L122-L131` evaluates all 20 epochs directly on each target test set (per-target oracle selection); `model/adapter.py#L230-L246` applies `gaussian_blur2d(9x9, sigma=1.5)` pre-upsampling on the `37x37` grid (`~126x126 px` blur).
- **Author Claims vs Evidence:** Claims SOTA across industrial & medical benchmarks; published Table 2/3 spans `N in {2, 3, 4, 6}` per-dataset peaks rather than a single universal `(N, epoch)` checkpoint.

## 2. AnomalyCLIP
- **Citation:** Qihang Zhou, Guansong Pang, Yu Tian, Shibo He, Jiming Chen. *"AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection."* arXiv:2310.18961v12, **ICLR 2024**.
- **Access Status:** `full_text_html_verified`.
- **Bibliographic Audit Note:** Verified venue comment is **ICLR 2024** (some secondary tables mis-label it as AAAI 2024).
- **Core Mechanism:** Object-agnostic learnable prompt embeddings + Diagonally Prominent Attention Map (DPAM, Sec 3.2 & Appendix C) replacing last layers' Q-K self-attention with V-V attention to preserve local spatial consistency.
- **Relevance:** Establishes object-agnostic normality/abnormality text prompting; lacks dynamic image-conditioned prompt synthesis and incurs dense ViT token compute.

## 3. AdaCLIP
- **Citation:** Yunkang Cao, Jiangning Zhang, Luca Frittoli, Yuqi Cheng, Weiming Shen, Giacomo Boracchi. *"AdaCLIP: Adapting CLIP with Hybrid Learnable Prompts for Zero-Shot Anomaly Detection."* arXiv:2407.15795v1, **ECCV 2024**.
- **Access Status:** `full_text_html_verified`.
- **Core Mechanism:** Sec 4.2–4.6 combines static learnable prompts with dynamic per-image visual-conditioned prompts injected inside deep layers + Hybrid Semantic Fusion Module.
- **Limitations vs Our Design:** Dynamic prompts require re-running transformer blocks; uses dense visual tokens (`1370` at `518px`).

## 4. AA-CLIP
- **Citation:** Wenxin Ma, Xu Zhang, Qingsong Yao, Fenghe Tang, Chenxu Wu, Yingtai Li, Rui Yan, Zihang Jiang, S. Kevin Zhou. *"AA-CLIP: Enhancing Zero-shot Anomaly Detection via Anomaly-Aware CLIP."* arXiv:2503.06661v1, **CVPR 2025**.
- **Access Status:** `full_text_html_verified`.
- **Core Mechanism:** Sec 3.2 two-stage adaptation: Stage 1 disentangles normal/abnormal text anchors; Stage 2 aligns patch visual features via linear residual adapters.
- **Limitations:** Static text anchors once trained; no spatial multi-scale Conv-LoRA inductive bias and no token pruning.

## 5. AF-CLIP
- **Citation:** Qingqing Fang, Wenxi Lv, Qinliang Su. *"AF-CLIP: Zero-Shot Anomaly Detection via Anomaly-Focused CLIP Adaptation."* arXiv:2507.19949v1, **ACM MM 2025**.
- **Access Status:** `full_text_html_verified`.
- **Core Mechanism:** Sec 4.1 multi-scale spatial aggregation prior to lightweight visual adapter + Sec 4.2 learnable generic state prompts + Sec 4.3 patch alignment loss.
- **Limitations:** Dense computation over all patches; static state prompts without post-encoder prototype conditioning.

## 6. CoPS (Closest Prompt-Synthesis Competitor)
- **Citation:** Qiyu Chen, Zhen Qu, Wei Luo, Haiming Yao, Yunkang Cao, Yuxin Jiang, Yinan Duan, Huiyuan Luo, Chengkan Lv, Zhengtao Zhang. *"CoPS: Conditional Prompt Synthesis for Zero-Shot Anomaly Detection."* arXiv:2508.03447v2, **CVPR 2026 Findings**.
- **Access Status:** `full_text_html_verified`.
- **Core Mechanism:**
  - **Sec 3.4, Eq. (2) ESTS:** Cross-attention (`W_q, W_k, W_v in R^{C x C}`) + FFN extracting normal/abnormal prototypes injected into prompt token embeddings.
  - **Sec 3.5 ICTS:** Variational Autoencoder (VAE) sampling implicit class tokens.
  - **Sec 3.7:** Synthesized prompts are fed back through the **CLIP Text Encoder for every test image**.
- **Author Claims vs Evidence:** Claims `+1.4%` image AUROC / `+1.9%` pixel AUROC over prior SOTA across 13 datasets, at the cost of heavy VAE + `C x C` cross-attention + per-image Text Encoder execution.

## 7. KeepAD (Closest Token-Pruning Competitor)
- **Citation:** Yanning Hou, Jingyuan Zhang, Xiaoyun Wang, Qixiang Ma, Sihang Zhou, Ke Xu. *"Keep the Needle, Prune the Haystack: Defect-Preserving Token Pruning for Efficient Zero-Shot Anomaly Detection."* arXiv:2608.03681v3 (2026).
- **Access Status:** `full_text_html_verified`.
- **Core Mechanism:**
  - **Sec 3.2, Eq. (1)–(2):** Trainable `W_q^l, W_k^l` selectors at L8/L12 with $2\times 2$ block coverage + 8x8 cell rescue; prototype-guided deep selection; dense-to-sparse self-distillation (Sec 3.3); dense recovery (Sec 3.4).
- **Limitations:** Drops pruned tokens completely (no merged background token with $+\log(N_{\text{merged}})$ Softmax mass conservation), lacks norm-aware register/sink isolation, and lacks Carry-Forward dense grid reconstruction for 2D multi-scale Conv-LoRA layers.

## 8. Vision Transformers Need Registers
- **Citation:** Timothée Darcet, Maxime Oquab, Julien Mairal, Piotr Bojanowski. *"Vision Transformers Need Registers."* arXiv:2309.16588v2, **ICLR 2024**.
- **Access Status:** `full_text_html_verified`.
- **Core Mechanism:** Sec 2.1 documents high-norm outlier ("sink") tokens appearing in redundant background patches of large ViTs (repurposed for internal global scratchpad computation, corrupting dense local maps). Sec 2.2 adds register tokens during pretraining.
- **Relevance:** Frozen OpenAI CLIP ViT-L/14@336px was pretrained *without* registers, so high-norm outlier tokens persist at inference. Our M3 isolates them dynamically as ViT-internal sinks (`keep` inside ViT attention, `0.0` leakage via masked 3x3 neighbor inpainting + sink-excluded Det pooling) without retraining CLIP.

## 9. Token Merging (ToMe)
- **Citation:** Daniel Bolya, Cheng-Yang Fu, Xiaoliang Dai, Peizhao Zhang, Christoph Feichtenhofer, Judy Hoffman. *"Token Merging: Your ViT But Faster."* arXiv:2210.09461v3, **ICLR 2023 Oral**.
- **Access Status:** `full_text_html_verified`.
- **Core Mechanism:** Sec 3 Eq. (1) introduces bipartite soft matching + **Proportional Attention** (`softmax(Q K^T / sqrt(d) + log s)`) so merged tokens retain Softmax probability mass proportional to merged token count $s$.
- **Relevance & Gap:** Designed for global image classification/MAE without defect-preservation, without sink isolation, and without dense pixel map reconstruction.

## 10. Conv-LoRA
- **Citation:** Zihan Zhong, Zhiqiang Tang, Tong He, Haoyang Fang, Chun Yuan. *"Convolution Meets LoRA: Parameter Efficient Finetuning for Segment Anything Model."* arXiv:2401.17868, **ICLR 2024**.
- **Access Status:** `full_text_html_verified`.
- **Core Mechanism:** Injects lightweight 2D convolutions inside LoRA bottleneck to restore local inductive priors in ViT segmentation adaptation.

## 11. RepVGG & RepAdapter
- **Citations:**
  - Xiaohan Ding et al., *"RepVGG: Making VGG-style ConvNets Great Again"*, arXiv:2101.03697v3, **CVPR 2021**.
  - Gen Luo et al., *"Towards Efficient Visual Adaption via Structural Re-parameterization"*, arXiv:2302.08106v2 (2023).
- **Access Status:** `full_text_html_verified`.
- **Core Mechanism:** Multi-branch linear training topologies (`3x3 || 1x1 || id`) algebraically folded into a single operator at `eval()` for zero extra inference branching overhead.
