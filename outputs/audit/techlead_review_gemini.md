# Red-Team Technical & Scientific Audit Report (`nextgen_acd_clip`)

**Reviewer Role:** Adversarial CVPR / IEEE-TMI Area Chair + Principal PyTorch Tech-Lead (Gemini)  
**Target Workspace:** `d:\Documents\OU-TongHop-Project\ACD-CLIP++\nextgen_acd_clip` (Read-Only on `src/`, `tests/`, `hooks/`, `.claude/`, `skills/`, `frozen_plan.md`)  
**Reference Baseline:** `d:\Documents\OU-TongHop-Project\ACD-CLIP++\ACD-CLIP-Plus` (Unmodified)  
**Verdict Summary:** **NO-GO FOR PHASE 3 GPU** — Phát hiện **6 lỗi `[P0]`** (gồm rò rỉ checkpoint `1.16 GB`/epoch, lỗi stale cache khi `load_state_dict()`, nhánh `decoder.gate_scale/bias` chết đạo hàm + đảo ngược cơ chế, bẫy RAM `> 24 GB` & `compute_pro_score` chậm ~`62 phút`/lần trên `Medical-6`, treo vòng lặp vô hạn khi bootstrap `Colon_*`, `ZeroOrigin` neo vào nhiễu ngẫu nhiên Kaiming + thiếu AMP/grad-checkpointing/runner) và **6 lỗi `[P1]`** (bỏ quên `merged_bg` trong `Carry-Forward`, lỗ hổng `Pre-LN Jensen` trong Mệnh đề 2 trên ảnh thật & `BF16`, rò rỉ sink qua `DWRepConvLoRA 5x5`, `BinaryDiceLoss` triệt tiêu gradient trên ảnh bình thường, lệch `Pooled Micro` vs `Macro`, và thiếu `Patient/Video Cluster Bootstrap`).

---

## 1. Executive Summary Table

| ID | Severity | Axis | Exact Location (`file:lines`) | 1-Line Root Cause | GPU Go / No-Go Impact |
|---|---|---|---|---|---|
| **P0-1** | **P0** | Axis 2 | [src/train.py#L249-L258](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py#L249-L258), [src/model.py#L62-L63](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py#L62-L63) | Checkpoint filter chỉ loại `clipmodel.*`, làm rò rỉ toàn bộ `image_encoder.*` (`1,163.89 MB` frozen ViT) khiến mỗi checkpoint nặng `1,185.81 MB` thay vì `3.87 MB`. | **NO-GO** (~320 GB I/O & đĩa thừa qua 3 seeds × ablations) |
| **P0-2** | **P0** | Axis 1, 2 | [dw_rep_conv_lora.py#L80-L116](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/dw_rep_conv_lora.py#L80-L116), [clip_anchored_heads.py#L50-L77](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/clip_anchored_heads.py#L50-L77), [query_subspace_dcs.py#L90-L114](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/query_subspace_dcs.py#L90-L114) | Gọi `load_state_dict()` sau `model.eval()` giữ nguyên cache `_folded_*` cũ, gây sai lệch `41.872` trên đầu ra `eval()`. | **NO-GO** (Đánh giá sai trọng số checkpoint âm thầm) |
| **P0-3** | **P0** | Axis 1, 3 | [sink_safe_pruning.py#L259-L295](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py#L259-L295), [src/model.py#L476](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py#L476) | `ScaleAdaptiveDualKernelDecoder` chỉ chạy cổng khi `test_mode=True` (`grad=None` lúc train); công thức `max-mean >= 0` ép `w_fine >= 0.5` và ưu tiên `fine` cho polyp to (`0.999995`) hơn vi tổn thương mờ (`0.831`). | **NO-GO** (Nhánh học chết & cơ chế giải mã ngược đặc tả) |
| **P0-4** | **P0** | Axis 2, 4 | [src/evaluate.py#L79-L88](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/evaluate.py#L79-L88), [src/metrics.py#L43-L93](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/metrics.py#L43-L93), [src/metrics.py#L149-L156](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/metrics.py#L149-L156) | `evaluate.py` nối toàn bộ `maps_np` vào RAM (`>24 GB` trên `BrainMRI`); `compute_pro_score` lặp 200 ngưỡng tốn ~`62 phút`/lần trên `Medical-6`; `paired_seed_image_bootstrap` treo vô hạn trên `Colon_*`. | **NO-GO** (OOM / treo cứng / tốn hàng chục giờ CPU hậu kiểm) |
| **P0-5** | **P0** | Axis 1, 2, 3 | [pillar3_training.py#L96-L113](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/pillar3_training.py#L96-L113), [src/train.py#L149-L262](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py#L149-L262) | `ZeroOrigin` neo `lora_A` vào nhiễu Kaiming (`norm=33.44`) trong khi `AdamW(weight_decay=1e-4)` kéo `m_i_w/LN` về 0; `retain_graph=True` lãng phí VRAM; thiếu `AMP`, `grad_checkpointing`, `StepLR`, `HPA-DSR`. | **NO-GO** (Chệch phương trình tối ưu & OOM khi bật `use_tta_distill`) |
| **P0-6** | **P0** | Axis 4 | [run_benchmark.py#L1-L104](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/skills/zsad-benchmark/scripts/run_benchmark.py#L1-L104), [aggregate_runs.py#L1-L39](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/skills/zsad-benchmark/scripts/aggregate_runs.py#L1-L39), [src/config.py#L41](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/config.py#L41) | `run_benchmark.py` không thể chạy train/eval đầu-cuối; `aggregate_runs.py` không gọi bootstrap/Holm-Bonferroni (`# noqa: F401`); thiếu hoàn toàn `.jsonl` của `BTAD/MPDD/RSDD` trong `HUB_DIR`. | **NO-GO** (Không có pipeline chạy hàng loạt & kiểm định `frozen_plan.md`) |
| **P1-1** | **P1** | Axis 1 | [src/model.py#L354-L362](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py#L354-L362), [sink_safe_pruning.py#L177-L191](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py#L177-L191) | `scatter_carry_forward_grid` vứt bỏ hoàn toàn `x[-1]` (`merged_bg` sau L16/L24 có delta $L_2 = 6.54$ và $15.35$), làm vùng nền bị cắt đóng băng ở L8 khi đi qua `DWRepConvLoRA`. | Ảnh hưởng trực tiếp chất lượng biên & AP vùng nền |
| **P1-2** | **P1** | Axis 1, 6 | [mathematical_proofs.md#L23-L39](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/docs/mathematical_proofs.md#L23-L39), [sink_safe_pruning.py#L152-L175](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py#L152-L175) | Gộp token nền trước `ln_1` gây phóng đại chuẩn `1.979×` trên ảnh `VisA` thật (`dense_bg_attn=0.2278` vs `prop=0.0790`), và dưới `BF16` sai số `eps=0` tăng `50,000×` lên `0.00958`. | Bắt bẻ trực tiếp từ Reviewer #2 về Mệnh đề 2 |
| **P1-3** | **P1** | Axis 1, 3 | [src/model.py#L301-L329](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py#L301-L329), [sink_safe_pruning.py#L194-L230](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py#L194-L230), [lite_protocops.py#L106-L115](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/lite_protocops.py#L106-L115) | `DWRepConvLoRA 5x5` làm loang nhiễu sink ra patch lân cận (`seg diff=0.0335`, `det diff=0.9293`) trước khi inpaint; `inpaint` không chuẩn hóa $L_2$ (`norm=0.5774`); `Stage-1 rough_risk` phẳng (`0.442` vs `0.463`); `k_up.bias` chết gradient. | Sai lệch tuyên bố "0.0 sink leakage" end-to-end & `LiteProtoCoPS` chậm hội tụ |
| **P1-4** | **P1** | Axis 3, 4 | [src/train.py#L59-L76](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py#L59-L76), [src/evaluate.py#L62-L87](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/evaluate.py#L62-L87) | `BinaryDiceLoss(smooth=1e-5)` triệt tiêu đạo hàm ảnh bình thường xuống `1.39e-10` (44.5% tập `VisA`); `evaluate.py` tính `Pooled Micro` lệch với `Macro` theo class (`97.84` vs `98.84` AUC). | Ảnh hưởng hội tụ & làm lệch bảng so sánh `VisA/MVTec` |
| **P1-5** | **P1** | Axis 4 | [src/metrics.py#L118-L178](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/metrics.py#L118-L178), [frozen_plan.md#L25-L32](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/frozen_plan.md#L25-L32) | `Liver` (`1,493` lát cắt) chỉ có `10` prefix bệnh nhân; `Retina` (`1,805` ảnh) chỉ có `15` prefix; `Colon` là frame liên tiếp từ 15–29 video. Image-level bootstrap vi phạm giả định i.i.d. | Phản biện thống kê nặng tại Q1/IEEE TMI |
| **P1-6** | **P1** | Axis 2, 6 | [src/train.py#L118-L136](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py#L118-L136), [mathematical_proofs.md#L43-L51](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/docs/mathematical_proofs.md#L43-L51) | Bật/tắt `eval()/train()` gập lại toàn bộ trọng số mỗi mini-batch khi `use_tta_distill=True`; Mệnh đề 3 bỏ qua vai trò chuẩn hóa `ln_post` & norm-rescale CLIP trong hằng số Rademacher; chưa đo overhead CUDA của `gather/scatter`. | Chi phí huấn luyện TTA `5x` & rủi ro Gate M3 (`< 1.5x` GPU speedup) |
| **P2-1** | **P2** | Axis 5 | [.claude/hooks/check_code.py#L26-L139](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/.claude/hooks/check_code.py#L26-L139), [tests/](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/tests) | `check_code.py` bị lách bởi `AnnAssign`, alias biến, `**kwargs`, import `MEDICAL_6_LOCKED_TEST`, tên file không bắt đầu bằng `tune_`; thiếu test cho `train.py:main`, `evaluate.py`, `metrics.py`. | Lỗ hổng bảo vệ tự động & kiểm thử hồi quy |

---

## 2. Detailed Findings

### [P0-1] Rò rỉ 1.16 GB `image_encoder.*` Bị Đóng Băng Trong Mọi Checkpoint Huấn Luyện
- **Severity:** `P0` (Axis 2)
- **Location:** [src/train.py#L249-L258](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py#L249-L258), [src/model.py#L62-L63](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py#L62-L63)
- **Mechanism:** Trong `SparseSubProtoCoPSACDCLIP.__init__`, mô hình lưu đồng thời `self.clipmodel = clip_model` và alias `self.image_encoder = clip_model.visual`. Khi lưu checkpoint ở cuối mỗi epoch (`src/train.py#L255`), lệnh lọc chỉ viết:
  ```python
  "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("clipmodel.")}
  ```
  Do `image_encoder` là một sub-module cấp 1 khác tên `"clipmodel."`, `model.state_dict()` xuất toàn bộ 24 block của `CLIP ViT-L/14` dưới prefix `image_encoder.*` (`1,163.89 MB`), cộng thêm `18.05 MB` các buffer sao chép cố định (`base_proj`, `ln_post_weight`, `ln_post_bias` nhân 6 đầu `Seg/Det`). Mô hình chỉ có `~3.87 MB` tham số học được nhưng mỗi file `.pth` phình lên **`1,185.81 MB`** (`306×`). Ngoài ra checkpoint không lưu `optimizer`, `scheduler`, `scaler`, hay `lite_protocops._cached_t0` để resume đúng chuẩn `ACD-CLIP-Plus/h2_clean/contract.py`.
- **Live Empirical Proof:**
  - Command:
    ```powershell
    nextgen_acd_clip\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'nextgen_acd_clip'); import torch; from src.clip_backbone import load_frozen_clip; from src.model import SparseSubProtoCoPSACDCLIP; clip_m, tok = load_frozen_clip(device='cpu', verify_hash=False); m = SparseSubProtoCoPSACDCLIP(clip_m, tokenizer_fn=tok); sd = {k: v for k, v in m.state_dict().items() if not k.startswith('clipmodel.')}; total_bytes = sum(v.numel()*v.element_size() for v in sd.values()); img_enc_bytes = sum(v.numel()*v.element_size() for k, v in sd.items() if k.startswith('image_encoder.')); buf_bytes = sum(v.numel()*v.element_size() for k, v in sd.items() if 'base_proj' in k or 'ln_post_' in k); train_bytes = sum(p.numel()*p.element_size() for p in m.trainable_parameters()); print({'saved_tensors': len(sd), 'saved_mb': round(total_bytes/1024**2, 2), 'leaked_image_encoder_mb': round(img_enc_bytes/1024**2, 2), 'buffers_mb': round(buf_bytes/1024**2, 2), 'actual_trainable_mb': round(train_bytes/1024**2, 2)})"
    ```
  - Observed Output:
    `{'saved_tensors': 420, 'saved_mb': 1185.81, 'leaked_image_encoder_mb': 1163.89, 'buffers_mb': 18.05, 'actual_trainable_mb': 3.87}`
- **Why Prior Tests Missed It:** `tests/test_m4_backward_and_familysafe.py` chỉ gọi `train_one_step`, chưa từng chạy `src/train.py:main()` hoặc kiểm tra kích thước checkpoint xuất ra đĩa.
- **Exact Fix Spec:** Tạo helper `model.adapter_state_dict()` chỉ trả về các tham số có `requires_grad=True` (kèm các hyperparameter kiến trúc như `n_groups`, `keep_ratios`, `alpha_current`, `optimizer`, `seed`, `rng_state`); khi đánh giá dùng `load_state_dict(..., strict=False)` sau khi xác minh đầy đủ khóa trainable.

---

### [P0-2] Stale Folded Weights Cache Khi `load_state_dict()` Sau `model.eval()`
- **Severity:** `P0` (Axis 1 & 2)
- **Location:** [dw_rep_conv_lora.py#L80-L116](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/dw_rep_conv_lora.py#L80-L116), [clip_anchored_heads.py#L50-L77](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/clip_anchored_heads.py#L50-L77), [query_subspace_dcs.py#L90-L114](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/query_subspace_dcs.py#L90-L114)
- **Mechanism:** Các module gập nhánh lưu kết quả gập vào thuộc tính Python `_folded_dw_weight`, `_folded_proj`, `_folded_weight` khi `.eval()` được gọi. Nếu người dùng khởi tạo `model.eval()` trước rồi mới nạp trọng số bằng `model.load_state_dict(...)` (thói quen rất phổ biến khi quét nhiều checkpoint trên GPU), `load_state_dict()` chỉ ghi đè `Parameter` gốc (`lora_A`, `lora_B`, `dw_3x3`, `k_down`, `k_up`) mà không xóa hoặc tính lại `_folded_*`. Kết quả là `forward()` tiếp tục chạy bằng trọng số khởi tạo ngẫu nhiên cũ!
- **Live Empirical Proof (`task-404`):**
  - Command: Nạp `m_donor.state_dict()` (đã nhiễu trọng số $\sigma=0.25$) vào `m_eval` đã ở trạng thái `.eval()`, so sánh `m_eval.dw_adapters[0](x)` trước và sau khi gọi lại `m_eval.eval()`.
  - Observed Output:
    `STALE_FOLDED_LOAD_BUG_MAX_DIFF: 41.87211`
- **Why Prior Tests Missed It:** `tests/test_m1_parity.py#L82-L107` chỉnh sửa trọng số trực tiếp trên `model` rồi gọi `model.set_folded_eval(True)` bằng tay; chưa có test kiểm tra chuỗi `model.eval(); model.load_state_dict(...)`.
- **Exact Fix Spec:** Đăng ký `self.register_load_state_dict_post_hook(...)` trong cả 3 lớp `DWRepConvLoRA`, `CLIPAnchoredLowRankHead`, `FactorizedKeyProj` để xóa cache cũ và tái gập ngay lập tức nếu `not self.training`.

---

### [P0-3] `ScaleAdaptiveDualKernelDecoder` Bị Đứt Đạo Hàm Hoàn Toàn (`grad=None`) & Đảo Ngược Cơ Chế Lọc Theo Tỉ Lệ Tổn Thương
- **Severity:** `P0` (Axis 1 & 3)
- **Location:** [sink_safe_pruning.py#L259-L295](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py#L259-L295), [src/model.py#L476](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py#L476)
- **Mechanism:**
  1. **Tham số chết hoàn toàn:** Trong `ScaleAdaptiveDualKernelDecoder.forward()`, nhánh điều biến `w_fine * fine + (1.0 - w_fine) * coarse` nằm trong khối `if test_mode:`. Suốt quá trình huấn luyện (`test_mode=False`), `forward()` trả về thẳng `smoothed = mean_logits`, khiến `decoder.gate_scale` và `decoder.gate_bias` luôn có `grad = None` và vĩnh viễn kẹt ở `(1.0, 0.0)`.
  2. **Đảo ngược thiết kế `fine` vs `coarse`:** Lúc `test_mode=True`, cổng tính `peak_conc = (margin.amax() - margin.mean()).detach()` rồi qua `w_fine = sigmoid(1.0 * peak_conc + 0.0)`. Vì `max - mean >= 0` luôn không âm, **`w_fine` luôn nằm trong `[0.50, 1.0)`** (không bao giờ kích hoạt nhánh `7×7` chiếm ưu thế!). Nghiêm trọng hơn, một polyp đại tràng lớn độ tương phản cao (`Colon_Kvasir`, `16%` diện tích) có biên độ `margin` lớn hơn hẳn một vi tổn thương gan độ tương phản thấp (`Liver CT`, `1%` diện tích), dẫn đến polyp to nhận `w_fine = 0.999995` (gần như tắt hoàn toàn `7×7`), ngược 180° so với mục tiêu tại [phase1a_forensic_report.md#L40](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/docs/phase1a_forensic_report.md#L40)!
- **Live Empirical Proof (`task-400` & `task-402`):**
  - Observed Output (Backward check ở `alpha=0.0` và `alpha=0.2`):
    `GRAD_PROBE_alpha_0.0: {'none_grad_params': ['decoder.gate_scale', 'decoder.gate_bias'], ... 'scale_decoder_gate': 0.0}`
    `GRAD_PROBE_alpha_0.2: {'none_grad_params': ['decoder.gate_scale', 'decoder.gate_bias'], ... 'scale_decoder_gate': 0.0}`
  - Observed Output (Decoder Gate Behavior):
    `DECODER_GATE: faint_micro_lesion_1pct {'peak_conc': 1.589, 'w_fine': 0.830543}`
    `DECODER_GATE: giant_polyp_16pct {'peak_conc': 12.117, 'w_fine': 0.999995}`
- **Why Prior Tests Missed It:** `tests/test_m4_backward_and_familysafe.py#L76` lọc `if p.requires_grad and p.grad is not None:`, nên âm thầm bỏ qua mọi tham số có `grad is None`! Ngoài ra không có unit test nào kiểm chứng tính đơn điệu của `ScaleAdaptiveDualKernelDecoder` theo diện tích tổn thương.
- **Exact Fix Spec:** Chạy nhánh `Dual-Kernel` cả khi `training=True` (nếu muốn học `gate_scale/gate_bias`), đồng thời thay `peak_conc` tuyệt đối bằng **tỉ số không gian bất biến biên độ** (như tỉ lệ diện tích vượt ngưỡng hoặc phân số năng lượng vùng dương `(margin > 0).float().mean()` / `sum(relu(margin)) / (max(relu(margin)) * H * W)`), căn chỉnh tâm sigmoid tại điểm chuyển giao `~5%` diện tích để tổn thương `< 2%` cho `w_fine -> 1.0` (`3×3`) và vùng rộng `> 10%` cho `w_fine -> 0.0` (`7×7`).

---

### [P0-4] Bẫy RAM `> 24 GB` Trên `BrainMRI`, Vòng Lặp `compute_pro_score` Chậm ~`62 Phút`/Lần Trên `Medical-6`, & Treo Vô Hạn Khi Bootstrap `Colon_*`
- **Severity:** `P0` (Axis 2 & 4)
- **Location:** [src/evaluate.py#L79-L88](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/evaluate.py#L79-L88), [src/metrics.py#L43-L93](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/metrics.py#L43-L93), [src/metrics.py#L149-L156](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/metrics.py#L149-L156)
- **Mechanism:**
  1. **Tràn RAM khi đánh giá exact:** `evaluate.py#L79-L86` dồn toàn bộ `all_maps` vào `maps_np = np.concatenate(...)` trên RAM (`3,715 × 518 × 518 × 4 bytes = 3.99 GB` cho riêng `maps_np` `BrainMRI`, cộng `3.99 GB` trong list, `1.00 GB` `masks_np`, rồi `compute_exact_auroc_ap` ép lên `float64` thành `7.97 GB` + mảng sort của `sklearn` `> 24–32 GB`), không hề tận dụng `ExactBinaryAccumulator` ghi đệm đĩa đã có sẵn trong `ACD-CLIP-Plus/h2_clean/exact_metrics.py`.
  2. **Điểm nghẽn cổ chai `compute_pro_score`:** `metrics.py#L77-L83` lặp `200` ngưỡng tuyến tính, tại mỗi ngưỡng tính `(bg_scores >= thr).mean()` trên `~1 tỷ` pixel nền và duyệt Python list comprehension qua toàn bộ thành phần liên thông. Đo trên 20 ảnh thực tế mất `8.235s`, tương đương **`25.5 phút`** cho riêng `BrainMRI` và **`~62 phút`** cho 1 vòng `Medical-6` per checkpoint (khi `masks` có nhiều hạt nhiễu trên 20 ảnh ở `task-390`, `labeled == cc_id` còn lỗi `_ArrayMemoryError`).
  3. **Treo vô hạn trên `Colon_*`:** `paired_seed_image_bootstrap` (`metrics.py#L152-L156`) dùng `while True:` lấy mẫu có hoàn lại cho tới khi có cả nhãn `0` và `1`. Nhưng 3 tập `Colon_clinicDB` (`612`), `Colon_colonDB` (`380`), và `Colon_Kvasir` (`1,000`) chỉ chứa toàn ảnh có polyp (`label = 1` cho 100% ảnh, [dataset_card.md#L13-L15](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/docs/dataset_card.md#L13-L15)), khiến vòng lặp treo vĩnh viễn!
- **Live Empirical Proof (`task-390`, `task-400`, `task-404`):**
  - `task-400` (`PRO_REALISTIC_20`): `{'pro': 0.1494, 'sec_20': 8.235, 'extrap_brain_3715_sec': 1529.7, 'extrap_med6_9005_sec': 3707.9}`
  - `task-404`: `COLON_BOOTSTRAP_TERMINATES_IN_1000_TRIES: False`
  - `task-390`: `numpy._core._exceptions._ArrayMemoryError` tại `src/metrics.py:65` (`region_mask = labeled == cc_id`).
- **Why Prior Tests Missed It:** Không có bất kỳ file test nào trong `tests/` import hoặc gọi `evaluate_dataset`, `compute_pro_score`, hay `paired_seed_image_bootstrap`.
- **Exact Fix Spec:** (a) Chuyển tính `AUROC/AP` pixel cấp tập lớn trong `evaluate.py` sang `ExactBinaryAccumulator` streaming; (b) Viết lại `compute_pro_score` bằng tích lũy histogram/quantile `np.searchsorted` (tính tất cả `200` ngưỡng chỉ trong **1 lượt quét** trên mỗi thành phần liên thông và trên nền, giảm thời gian từ ~`62 phút` xuống vài giây); (c) Trong `paired_seed_image_bootstrap`, hỗ trợ bootstrap theo ảnh cho **pixel/per-image AP/AUROC** (không chỉ 1D image score) và chặn sớm nếu `labels` đầu vào chỉ có 1 lớp thay vì `while True:`.

---

### [P0-5] `ZeroOriginFamilySafeAnchor` Neo `lora_A` Vào Nhiễu Ngẫu Nhiên + Xung Đột `AdamW weight_decay` + Thiếu AMP / `grad_checkpointing` / `retain_graph=True` Lãng Phí VRAM Trong `src/train.py`
- **Severity:** `P0` (Axis 1, 2 & 3)
- **Location:** [pillar3_training.py#L96-L113](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/pillar3_training.py#L96-L113), [src/train.py#L149-L262](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py#L149-L262)
- **Mechanism:**
  1. `ZeroOriginFamilySafeAnchor.__init__` (`pillar3_training.py#L103`) lưu bản sao `param.detach().float().clone()` cho **mọi** tham số, biến ma trận khởi tạo ngẫu nhiên Kaiming/Xavier của `lora_A` (`dw_adapters`, `seg_proj`, `det_proj`) và `vision_text_q/k` thành tâm điểm neo (`||dw_rep_conv_lora||_0 = 33.44`, `||seg_lowrank_head||_0 = 31.98`). Phép neo $(A - A_0)^2$ khóa chặt phép xoay bất biến của LoRA ($AB = (AR)(R^{-1}B)$) về một cấu hình ngẫu nhiên $A_0$, thay vì neo tích dư hiệu dụng $\|AB\|_F^2$ về `0`. Ngược lại, `optimizer = AdamW(..., weight_decay=1e-4)` (`src/train.py#L212`) lại kéo `m_i_w` (`0.15`), `id_scale` (`1.0`), và `LayerNorm.weight` (`1.0`) về **`0.0`**, đối chọi trực tiếp với lực neo kéo chúng về gốc bảo toàn CLIP!
  2. `src/train.py#L150` gọi `task_loss.backward(retain_graph=True)` giữ nguyên toàn bộ đồ thị kích hoạt 24 block ViT trong VRAM chỉ để chạy `anchor_loss.backward()`, mặc dù `anchor.loss` không hề phụ thuộc đồ thị forward (`RETAIN_GRAPH_FALSE_PARITY_MAX_DIFF: 0.0`).
  3. So với [ACD-CLIP-Plus/train.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/ACD-CLIP-Plus/train.py), `src/train.py` **thiếu hoàn toàn**: `--amp` (`autocast` + `GradScaler`), `--grad_checkpointing` (dù `src/model.py#L222` đã chờ cờ này), `StepLR(gamma=0.9)` (`src/train.py` chạy LR hằng `5e-4`), tách nhóm LR (`image_lr` / `text_lr` / `protocops_lr` / `no_weight_decay`), `hard_background_patch_ranking_loss` (`HPA-DSR`), và bộ đếm `non_finite_loss_skips` + resume identity.
- **Live Empirical Proof (`task-402`):**
  ```
  INIT_ORIGIN_NORMS: {'dw_rep_conv_lora': 33.4397, 'm_i_w': 8.3138, 'seg_lowrank_head': 31.9812, 'det_lowrank_head': 32.0735, 'task_layer_norms': 67.8823, 'query_subspace_dcs': 32.048, 'direction_logits': 0.0, 'compact_qk': 34.6904, 'lite_protocops': 9.6732, 'scale_decoder_gate': 1.0}
  RETAIN_GRAPH_FALSE_PARITY_MAX_DIFF: 0.0
  ```
- **Why Prior Tests Missed It:** `test_m4` chỉ chạy 2 bước FP32 với `batch_size=2` trên CPU, không chạy `src/train.py:main()` và không kiểm tra tương tác `weight_decay`, AMP, hoặc VRAM GPU.
- **Exact Fix Spec:** (a) Đổi `task_loss.backward(retain_graph=False)`; (b) Tách parameter groups trong `AdamW`: đặt `weight_decay=0.0` cho `m_i_w`, `id_scale`, `LayerNorm`, `bias`, và xây dựng `ZeroOriginFamilySafeAnchor` dựa trên độ lệch hàm hiệu dụng (hoặc neo `lora_A` với `wd=0`, chỉ phạt `||A @ B||` / `||B||` cho các lớp dư); (c) Bổ sung đầy đủ `--amp`, `--grad_checkpointing`, `StepLR`, và `HPA-DSR` vào `src/train.py:main()`.

---

### [P0-6] Pipeline Thực Thi & Thống Kê Trong `skills/zsad-benchmark/scripts/` Chưa Hoàn Chỉnh + Thiếu Manifests `BTAD/MPDD/RSDD`
- **Severity:** `P0` (Axis 4)
- **Location:** [run_benchmark.py#L1-L104](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/skills/zsad-benchmark/scripts/run_benchmark.py#L1-L104), [aggregate_runs.py#L1-L39](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/skills/zsad-benchmark/scripts/aggregate_runs.py#L1-L39), [src/config.py#L41](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/config.py#L41)
- **Mechanism:**
  1. `run_benchmark.py` hiện tại chỉ là hàm ghi log JSONL (`append_run_record`) và `--list`; không có mã điều phối chạy `train.py`, `evaluate.py`, `batch>=4 GPU throughput gate`, hay đối chứng `ACD-CLIP++`.
  2. `aggregate_runs.py` import `paired_seed_image_bootstrap` và `holm_bonferroni_adjust` nhưng gắn `# noqa: F401` (`aggregate_runs.py#L14`) — tức hoàn toàn không sử dụng! Khi chạy `--runs` nó chỉ in lại các dòng JSON thô. Thêm nữa, `evaluate.py` không xuất các mảng điểm dự đoán từng ảnh (`per_image_scores`) ra đĩa để `aggregate_runs.py` có dữ liệu chạy `Paired Seed x Image Bootstrap`.
  3. Dù [frozen_plan.md#L22](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/frozen_plan.md#L22) và [src/data.py#L62-L83](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/data.py#L62-L83) đăng ký `BTAD`, `MPDD`, `RSDD`, thư mục `HUB_DIR` hoàn toàn thiếu 3 tệp `.jsonl` này.
- **Live Empirical Proof (`task-427`):**
  ```
  HUB_JSONL: ['Brain.jsonl', 'Colon_Kvasir.jsonl', 'Colon_clinicDB.jsonl', 'Colon_colonDB.jsonl', 'Liver.jsonl', 'MVTec.jsonl', 'MVTec_all_supervised.jsonl', 'Retina.jsonl', 'VisA.jsonl']
  ```
- **Why Prior Tests Missed It:** Không có bài test nào kiểm tra `run_benchmark.py`, `aggregate_runs.py`, hay gọi `load_manifest("BTAD")`.
- **Exact Fix Spec:** Cho phép `evaluate.py` lưu per-image score/label summary (`.npz` / `.parquet`), nối `aggregate_runs.py` trực tiếp với `paired_seed_image_bootstrap` + `holm_bonferroni_adjust` để tự động kết luận `Supported / Inconclusive / Rejected` theo `frozen_plan.md`, và bổ sung script sinh manifest cho `BTAD/MPDD/RSDD` khi mount dữ liệu thật trên GPU.

---

### [P1-1] `Carry-Forward Grid` Vứt Bỏ Hoàn Toàn Token `merged_bg` Đã Cập Nhật Qua Các Tầng Sâu
- **Severity:** `P1` (Axis 1)
- **Location:** [src/model.py#L354-L362](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py#L354-L362), [sink_safe_pruning.py#L177-L191](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py#L177-L191)
- **Mechanism:** Khi đưa `[CLS, kept..., merged_bg]` qua Stage 2 (Layer 9–16) và Stage 3 (Layer 17–24), token nền gộp `x[-1]` biến đổi rất mạnh về biểu diễn ngữ nghĩa. Tuy nhiên tại `src/model.py#L356`:
  ```python
  sparse_patches = x[1:-1] if active_has_merged_bg else x[1:]
  dense_in = scatter_carry_forward_grid(carry_grid, sparse_patches, active_keep_indices)
  ```
  `x[-1]` bị ném bỏ không sử dụng! Kết quả là ~`35%–65%` patch nền giữ nguyên feature đóng băng từ tầng 8, nằm xen kẽ cạnh các patch kept đã cập nhật tới tầng 16/24 khi đi vào tích chập `5×5` của `DWRepConvLoRA`.
- **Live Empirical Proof (`task-418`):**
  ```
  CARRY_FORWARD_DISCARD: {'stage2_merged_bg_delta_l2': 6.5389, 'stage2_kept_delta_l2': 10.6783, 'stage3_merged_bg_delta_l2': 15.3504, 'stage3_kept_delta_l2': 24.991}
  ```
- **Why Prior Tests Missed It:** Chỉ kiểm tra shape `[1369, B, 1024]` và backward hữu hạn, không đối chiếu phần dư bảo toàn nền.
- **Exact Fix Spec:** Lưu lại `prev_merged_bg` trước khi vào resblock, sau khi kết thúc stage cộng phần dư $\Delta_{\text{bg}} = x[-1] - \text{prev\_merged\_bg}$ (hoặc kết hợp tuyến tính) vào đúng các vị trí `prune_mask` của `carry_grid` trước `scatter_carry_forward_grid`.

---

### [P1-2] Lỗ Hổng Thực Nghiệm & Giả Thiết `Pre-LN Jensen` Trong Mệnh Đề 2 Trên Token ViT Thật & `BF16`
- **Severity:** `P1` (Axis 1 & 6)
- **Location:** [mathematical_proofs.md#L23-L39](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/docs/mathematical_proofs.md#L23-L39), [sink_safe_pruning.py#L152-L175](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py#L152-L175)
- **Mechanism:**
  1. `gather_tokens_with_merged_bg` gộp trung bình token nền **trước** `block.ln_1`, nhưng Mệnh đề 2 chứng minh cận trên sai số dựa vào giả thiết $\|k_j - \bar{k}_{\text{bg}}\|_2 \le \epsilon_{\text{bg}}$ trên khóa **sau** `ln_1`. Vì `LayerNorm` chia cho độ lệch chuẩn, trung bình trước `ln_1` có phương sai nhỏ hơn rồi bị khuếch đại chuẩn lên tới `1.979×` so với trung bình các token đã qua `ln_1`. Trên ảnh `VisA` thật tại Block 9, tổng khối lượng chú ý nền giảm gần 3 lần (`0.2278` $\to$ `0.0790`).
  2. Mệnh đề 2 chỉ chặn phân bố attention `attn`, bỏ qua sai số từ trung bình $V$ (`Value`), và dưới `bfloat16` sai số ngay tại $\epsilon_{\text{bg}} = 0$ nhảy từ `1.82e-7` lên `0.00958` (`50,000×`) do độ phân giải thấp khi cộng `log(N)` vào `QK^T`.
- **Live Empirical Proof (`task-418`):**
  ```
  REAL_VIT_PROP2_AND_BF16: {'ln1_of_mean_norm': 34.7181, 'mean_of_ln1_norm': 17.5446, 'pre_ln_norm_inflation_x': 1.9788, 'real_dense_bg_attn_mass': 0.2278, 'real_prop_bg_attn_mass': 0.079, 'bf16_eps0_attn_l1_max': 0.00958}
  ```
- **Why Prior Tests Missed It:** `test_m3_sink_and_prop2.py` và `prop2_perturbation_curve.csv` kiểm tra bằng vector Gaussian tổng hợp ở `FP32` chứ không đo phân bố thật trên token Layer 8 của CLIP.
- **Exact Fix Spec:** Điều chỉnh phát biểu Mệnh đề 2 để tách riêng sai số $\epsilon_{\text{bg}}$ sau `ln_1` và sai số `Pre-LN Jensen` (hoặc gộp $M=4$ cụm nền thay vì 1 token nền duy nhất để giảm mạnh $\epsilon_{\text{bg}}$ trên ảnh nền phức tạp như PCB/Macaroni), đồng thời tính nhánh chú ý cộng `+log(N)` ở `FP32`.

---

### [P1-3] Rò Rỉ Sink Qua `DWRepConvLoRA 5×5`, Thiếu Re-Norm Sau Inpaint, `Stage-1 rough_risk` Phẳng & `k_up.bias` Chết Đạo Hàm
- **Severity:** `P1` (Axis 1 & 3)
- **Location:** [src/model.py#L301-L329](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py#L301-L329), [sink_safe_pruning.py#L194-L230](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py#L194-L230), [query_subspace_dcs.py#L75](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/query_subspace_dcs.py#L75), [lite_protocops.py#L106-L115](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/lite_protocops.py#L106-L115)
- **Mechanism:**
  1. `DWRepConvLoRA` chạy tích chập `3×3 || 5×5` **trước** bước `identify_norm_sink_tokens` và `inpaint_sink_tokens_3x3` (`src/model.py#L302-L317`), làm năng lượng token sink norm lớn loang trực tiếp vào 24 patch lân cận (tối đa `0.03353` vào `seg_clean` và `0.92925` vào `det_tokens_raw` quanh sink), phủ định tuyên bố "exact 0.0 influence/gradient leakage" ở cấp toàn mô hình! Đồng thời `inpaint_sink_tokens_3x3` không gọi `F.normalize` lại sau khi trung bình các lân cận (`norm = 0.5774` thay vì `1.0`).
  2. `build_class_t0` chiếu đặc trưng tầng văn bản trung gian (L4, L8) qua `ln_final @ text_projection` vốn chỉ hiệu chỉnh cho tầng 12 (`T0_L4_L8_L12_COS_WITH_TEXTPROJ = [0.9713, 0.9567, 0.9692]`), và trước khi adapter hội tụ, `rough_risk` tại Stage 1 gần như phẳng (`0.4423` nền vs `0.4633` vùng lỗi trên ảnh `VisA` bất thường), làm `top-k` nhặt `abnormal_proto` rất nhiễu ở những epoch đầu.
  3. `FactorizedKeyProj.k_up` có `bias=True` (`query_subspace_dcs.py#L75`): do `softmax(q @ (k + b) / s)` bất biến theo hằng số `q @ b` trên mọi stage $g$, toàn bộ `vision_text_k.*.k_up.bias` có đạo hàm `< 1e-10`. Ngoài ra `lite_protocops.out_proj.weight = 0` làm toàn bộ 6 tensor đầu vào của `LiteProtoCoPS` có đạo hàm đúng `0.0` ở Step 1 kể cả khi `alpha=0.20`, và ở Step 2 phần biến thiên theo ảnh (`5.4e-5`) nhỏ hơn bias tĩnh (`0.001034`) `19×`.
- **Live Empirical Proof (`task-401`, `task-402`, `task-404`, `task-414`, `task-418`):**
  - `E2E_SINK_SMEARING_LEAK: {'seg_clean_max_diff': 0.03353, 'det_nonsink_max_diff': 0.92925, 'inpainted_sink_l2_norm': 0.5774, 'nonsink_l2_norm': 1.0}`
  - `STAGE1_ROUGH_RISK_CALIBRATION: {'fg_mean_risk': 0.4633, 'bg_mean_risk': 0.4423, 'risk_min': 0.3888, 'risk_max': 0.4977}`
  - `GRAD_PROBE_alpha_0.2: near_zero_grad_params` chứa toàn bộ `vision_text_k.*.k_up.bias` và `lite_protocops.proj_*`.
- **Why Prior Tests Missed It:** `test_m3_sink_and_prop2.py` kiểm tra từng hàm `inpaint_sink_tokens_3x3` và `sink_excluded_hybrid_det_pool` rời rạc mà không truyền token qua `DWRepConvLoRA`.
- **Exact Fix Spec:** (a) Nếu giữ cam kết 0-leakage toàn mô hình: phát hiện sink trên `x[1:]` trước `DW_0` (hoặc chặn ảnh hưởng sink trước nhánh Conv2d bằng zero-mask/inpaint trước conv); (b) Chuẩn hóa $L_2$ sau `inpaint_sink_tokens_3x3`; (c) Đặt `bias=False` ở `FactorizedKeyProj.k_up`; (d) Gắn `requires_grad_(False)` cho `lite_protocops` khi `alpha_current == 0.0` và kiểm tra độ phân tách `Delta_T(I)` qua nhiều epoch trên GPU.

---

### [P1-4] `BinaryDiceLoss(smooth=1e-5)` Làm Triệt Tiêu Gradient Ảnh Bình Thường & Lệch `Pooled Micro` vs `Macro` Trong `evaluate.py`
- **Severity:** `P1` (Axis 3 & 4)
- **Location:** [src/train.py#L41-L77](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py#L41-L77), [src/evaluate.py#L62-L87](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/evaluate.py#L62-L87)
- **Mechanism:** Trong [ACD-CLIP-Plus/utils.py#L111](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/ACD-CLIP-Plus/utils.py#L111), `BinaryDiceLoss` dùng `smooth = 1`. Khi đổi xuống `smooth = 1e-5` ở `src/train.py#L60`, trên 44.5% ảnh bình thường (`mask = 0`) của `VisA` (`268,324` pixel), ngay cả khi `p_anom = 0.001` khắp ảnh thì `loss = 0.99999994` và độ lớn gradient chỉ còn `1.39e-10` (yếu hơn `100,000×` so với `smooth=1.0`). Đồng thời `evaluate.py#L79-L86` gộp tất cả các class vào một vector để tính `AUROC/AP` (**Pooled Micro**), khác với **Macro-average theo từng class** của `ACD-CLIP-Plus/test.py#L525-L590`.
- **Live Empirical Proof (`task-400`):**
  - `NORMAL_FG_DICE_smooth_1e-05: {'loss': 0.99999994, 'grad_abs_max': 1.3889678296408192e-10}`
  - `NORMAL_FG_DICE_smooth_1.0: {'loss': 0.99628693, 'grad_abs_max': 1.3786724593956023e-05}`
  - `MACRO_VS_POOLED: {'macro_auc': 98.84, 'pooled_auc': 97.84, 'macro_ap': 91.11, 'pooled_ap': 90.23}`
- **Why Prior Tests Missed It:** Chưa có test kiểm tra magnitude của loss trên ảnh âm tính hoặc test so khớp quy ước Macro-per-class với `ACD-CLIP-Plus/test.py`.
- **Exact Fix Spec:** Khôi phục `smooth=1.0` trong `BinaryDiceLoss` (hoặc tắt Dice foreground khi `target.sum() == 0` và dùng `HPA-DSR`), ép `float()` trong `BinaryFocalLoss`, và trả về `macro_pixel_auroc / macro_pixel_ap` (theo từng class rồi trung bình) làm chỉ số chính cho `VisA/MVTec` bên cạnh `pooled`.

---

### [P1-5] Tương Quan Theo Bệnh Nhân / Video Trong `Medical-6` Phá Vỡ Giả Định I.I.D. Của `Image Bootstrap`
- **Severity:** `P1` (Axis 4)
- **Location:** [src/metrics.py#L118-L178](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/metrics.py#L118-L178), [frozen_plan.md#L25-L32](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/frozen_plan.md#L25-L32)
- **Mechanism:** Trên `Medical-6`, `Liver` (`1,493` lát cắt CT) chỉ đến từ **`10` nhóm/ca bệnh (`unique_stem_prefixes = 10`)**, `Retina` (`1,805` ảnh) chỉ từ **`15` ca (`unique_stem_prefixes = 15`)**, và `Colon_clinicDB` / `Colon_colonDB` là các khung hình liên tiếp cùng video nội soi. Nếu dùng `Paired Seed x Image Bootstrap` xem từng lát cắt là độc lập `i.i.d.`, phương sai ước lượng sẽ bị thu hẹp giả tạo và Reviewer #2 ở *IEEE TMI* / *MICCAI* sẽ bác bỏ giá trị kiểm định $p$-value.
- **Live Empirical Proof (`task-400`):**
  ```
  MED6_META: Brain {'n': 3715, 'unique_stem_prefixes': 777}
  MED6_META: Liver {'n': 1493, 'unique_stem_prefixes': 10}
  MED6_META: Retina {'n': 1805, 'unique_stem_prefixes': 15}
  ```
- **Why Prior Tests Missed It:** Kiểm tra trùng lặp ở `verify_data_integrity.py` chỉ đo *cross-split* (`VisA` vs `Medical-6`), không đo *within-target clustering*.
- **Exact Fix Spec:** Giữ `Seed x Image Bootstrap` theo `frozen_plan.md`, đồng thời bổ sung **Patient/Series Cluster Bootstrap** (lấy mẫu lại theo `stem_prefix` cho `Liver`, `Retina`, `Brain`) làm kiểm định độ vững trong bài báo.

---

### [P1-6] Đổi Chế Độ `eval()/train()` Mỗi Mini-Batch Khi Bật `TTA Distill` & Lỗ Hổng Tốc Độ / Rademacher (Mệnh Đề 3)
- **Severity:** `P1` (Axis 2 & 6)
- **Location:** [src/train.py#L118-L136](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py#L118-L136), [mathematical_proofs.md#L43-L51](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/docs/mathematical_proofs.md#L43-L51)
- **Mechanism:**
  1. `train_one_step` (`src/train.py#L118-L136`) gọi `model.eval()` rồi `model.train()` ở mỗi bước nếu `use_tta_distill=True`, kích hoạt `reparameterize()` / `fold_weights()` / `clear_*()` lặp đi lặp lại trên 12 tensor mỗi mini-batch, đồng thời 4 lượt forward `force_dense=True` làm chi phí train gấp `~5×`.
  2. Trong Mệnh đề 3 (`mathematical_proofs.md#L46`), cận Rademacher lấy hệ số $\sqrt{|\Theta_{\text{new}}|/|\Theta_{\text{old}}|} = 0.2684\times$ chỉ theo số tham số, bỏ qua hằng số Lipschitz từ norm-rescale trên đầu ra ViT (`_apply_dw_stage#L233-L237`) và thiếu chứng minh bằng đường cong overfitting trên GPU. Đồng thời như [phase2_prototype_validation.md#L33](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/docs/phase2_prototype_validation.md#L33) ghi nhận, speedup trên CPU chỉ đạt `1.342×` (chưa qua cổng `1.5×`) do chi phí `gather/scatter` và vẫn chạy `DWRepConvLoRA` + `seg/det_proj` dày đặc trên đủ `1,369` token mỗi tầng.
- **Exact Fix Spec:** Dùng `reparameterize_on_eval` flag hoặc tính trực tiếp teacher trong `torch.no_grad()` mà không đảo `model.eval()/train()` mỗi bước; đo ngay benchmark CUDA `batch in {4, 8, 16}` (M3 Gate) và nếu `gather/scatter` + `dense heads` kìm speedup `< 1.5×`, chỉ chiếu `seg_proj`/`det_proj` trên `active_keep_indices` hoặc giải mã một lần ở tầng cuối.

---

### [P2-1] Lỗ Hổng Kiểm Soát `check_code.py` & Thiếu Kiểm Thử Hồi Quy Trong `tests/`
- **Severity:** `P2` (Axis 5)
- **Location:** [.claude/hooks/check_code.py#L26-L139](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/.claude/hooks/check_code.py#L26-L139), [tests/](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/tests)
- **Live Empirical Proof (`task-399` / AST hook probe):**
  ```
  HOOK_BYPASS_PROBE: {'annassign_stride_in_config': {'hard_errors': 0, 'seed_warnings': 0}, 'var_alias_thresholds_in_eval': {'hard_errors': 0, 'seed_warnings': 0}, 'kwargs_unpack_in_eval': {'hard_errors': 0, 'seed_warnings': 0}, 'med6_import_in_train': {'hard_errors': 0, 'seed_warnings': 0}, 'unprefixed_tuning_script': {'hard_errors': 0, 'seed_warnings': 0}}
  ```
- **Exact Fix Spec:** Mở rộng `check_code.py` để bắt `ast.AnnAssign` (`PIXEL_STRIDE: int = 4`), `ast.ImportFrom` chứa `MEDICAL_6_LOCKED_TEST`, không chỉ dựa vào prefix `tune_`; bổ sung bộ test hồi quy cho toàn bộ P0/P1 (`test_train_checkpoint_roundtrip`, `test_load_state_dict_while_eval`, `test_all_trainable_params_receive_grad`, `test_evaluate_and_metrics_pro_bootstrap`, `test_prop2_bf16_and_e2e_sink_leak`).

---

## 3. Readiness Verdict: **NO-GO FOR PHASE 3 GPU**

Tuyệt đối **chưa chạy** huấn luyện GPU trên Modal / Lambda cho đến khi vá xong 6 blocker `[P0]` sau:
1. `[ ]` Sửa `src/train.py#L255` để loại `image_encoder.*` khỏi checkpoint (`1,185.81 MB -> 3.87 MB`) và thêm `load_state_dict` post-hook làm mới `_folded_*` khi đang ở `eval()`.
2. `[ ]` Xử lý tham số chết `decoder.gate_scale/bias` (`grad=None`) và công thức ngược chiều trên `ScaleAdaptiveDualKernelDecoder`.
3. `[ ]` Chuyển `src/evaluate.py` sang `ExactBinaryAccumulator` streaming + vector hóa `compute_pro_score` + vá vòng lặp vô hạn `Colon_*` trong `paired_seed_image_bootstrap` + thêm chế độ `Macro-per-class`.
4. `[ ]` Bỏ `retain_graph=True` ở `src/train.py#L150`, thêm `--amp` + `--grad_checkpointing` + `StepLR` + `HPA-DSR`, tách `weight_decay=0.0` cho `m_i_w/LN/id_scale` và sửa gốc neo `ZeroOriginFamilySafeAnchor`.
5. `[ ]` Bổ sung pipeline chạy benchmark đầu-cuối trong `run_benchmark.py` / `aggregate_runs.py` (kèm xuất `per_image_scores` và `Patient Cluster Bootstrap`), và cung cấp manifest + ảnh thật cho `MVTec`, `BTAD`, `MPDD`, `RSDD`.
6. `[ ]` Sau khi vá P0, chạy ngay **CUDA Throughput Gate (`batch >= 4`)** để xác nhận speedup `>= 1.5×` trước khi chi GPU cho toàn bộ 3 seeds × 6 ablation arms.
