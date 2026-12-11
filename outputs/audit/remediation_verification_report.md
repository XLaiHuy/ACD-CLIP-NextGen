# Báo Cáo Xác Minh Khắc Phục Toàn Diện (`nextgen_acd_clip` — WP-1 → WP-7)

**Ngày xác minh:** 2026-12-06  
**Môi trường thực thi:** Laptop CPU (`Intel i5-1130G7`, Windows, `.venv\Scripts\python.exe`) — **không có GPU CUDA cục bộ**  
**Trạng thái Reference Baseline (`ACD-CLIP-Plus`):** **KHÔNG ĐỔI (`0` sửa đổi)** — xác minh bằng `snapshot_sources.py --check` (`PASS: 23 executable sources and supporting evidence unchanged`)  
**Quyết định Gate:** **GO FOR MODAL GPU `cuda-gate`** (100% tiêu chí CPU, tính toàn vẹn toán học/thống kê, hợp đồng checkpoint, AST guard và 24/24 test hồi quy đã đạt; tốc độ suy luận/VRAM CUDA batch $\ge 4$ sẽ đo trực tiếp trên Modal GPU qua `run_benchmark.py cuda-gate`).

---

## 1. Bảng Đối Chiếu Toàn Bộ Phát Hiện (`Codex A–M` & `Gemini P0-1..P2-1`) — Before vs. After

| Codex | Gemini | Mức | Tệp & Ký Hiệu Đã Sửa | Hành Vi Before (Audit) | Bằng Chứng After (Xác Minh Sau Sửa Cuối) |
|---|---|---|---|---|---|
| **B** | **P0-1** | P0 | [src/model.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py) (`adapter_state_dict`, `load_adapter_state_dict`, `get_architecture_config`), [src/train.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py) (`main`), [src/evaluate.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/evaluate.py) (`load_model_from_checkpoint`) | Checkpoint nặng **`1,185.81 MB`** (rò rỉ `image_encoder.*` 1.16 GB + buffer CLIP); loader chấp nhận `state_dict={}`, bỏ qua missing/extra keys và không khóa `source_dataset`; thiếu resume RNG/optimizer/scheduler. | `adapter_e01.pth` nặng **`3.9042 MB`** (`103` tensors, `leaked_keys=0`); tách `resume_latest.pth` riêng; `load_adapter_state_dict({}, strict=True)` và lệch nguồn/CLI đều raise `ValueError`; split-run `epoch 1 -> resume epoch 2` khớp chạy liên tục `< 1e-5` (`test_checkpoint_size_contract_and_resume_parity PASSED`). |
| — | **P0-2** | P0 | [dw_rep_conv_lora.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/dw_rep_conv_lora.py), [clip_anchored_heads.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/clip_anchored_heads.py), [query_subspace_dcs.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/query_subspace_dcs.py) | Nạp `load_state_dict()` sau `model.eval()` giữ cache `_folded_*` cũ, sai lệch đầu ra tới **`41.872`**. | Thêm `register_load_state_dict_post_hook` tại cả 3 lớp để hủy cache & tái gập khi `not self.training`. Probe 3 & test `eval() -> load_adapter_state_dict()`: **`seg_max_diff=0.0`**, **`det_max_diff=0.0`**. |
| **A** | **P0-3** | P0 | [sink_safe_pruning.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py) (`ScaleAdaptiveDualKernelDecoder`), [src/model.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py) | Nhánh dual-kernel chỉ chạy khi `test_mode=True` (`grad=None` khi train); `max-mean` làm polyp 16% nhận `w_fine=0.999995` > vi tổn thương 1% (`0.831`). | Tách `return_probs` khỏi `test_mode`, luôn chạy trộn 3x3/7x7 cả lúc train/eval, dùng tỉ số diện tích bất biến biên độ `compute_w_fine`. Probe 4: `grad_raw_scale=3.69e-5`, `grad_bias=2.77e-4`; `w_fine(1%)=0.838111`, `amp_invariance_diff(10x)=0.0`, `w_fine(16%)=0.080957`. |
| **C, D** | **P0-4** | P0 | [src/metrics.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/metrics.py) (`ExactBinaryAccumulator`, `StreamingPROAccumulator`, `compute_pro_score`, `paired_seed_image_bootstrap`), [src/evaluate.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/evaluate.py) | Gom `> 24 GB` RAM trên `Brain`; `compute_pro_score([0,1],[0,1])` trả **`0.0`** và mất **`8.235s`** / 20 ảnh (`~62 phút` Medical-6); bootstrap `Colon_*` treo vô hạn. | Sửa `evaluate_dataset` dùng disk-spooled `ExactBinaryAccumulator` + `StreamingPROAccumulator`; PRO dùng `np.searchsorted` + nội suy tại `FPR=0.30` cố định. Probe 1: **`pro_perfect=1.0`**, **`pro_inverted=0.0`**, **`pro_tie=0.15`**, 20×518² chạy **`0.2092s`** (`39.4×` nhanh hơn). Probe 6: `Colon_*` dừng ngay **`0.000217s`** (`status="SINGLE_CLASS_NA"`). |
| **I, J** | **P0-5** | P0 | [pillar3_training.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/pillar3_training.py), [dw_rep_conv_lora.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/dw_rep_conv_lora.py), [src/train.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py) | `ZeroOrigin` neo `lora_A` vào nhiễu Kaiming (`33.44`); `weight_decay=1e-4` kéo `m_i_w/LN`; `retain_graph=True`; thiếu AMP/StepLR/HPA-DSR/ball projection. | `DWRepConvLoRA.lora_B` init `0`; `ZeroOriginFamilySafeAnchor` phân loại `strict_zero`/`init_point`/`unanchored` + `project_family_ball`; `build_optimizer` tách nhóm `weight_decay=0.0`; bỏ `retain_graph=True`; thêm AMP, `--grad_checkpointing`, `StepLR(0.9)`, `HPA-DSR`. Probe 7: **`step0_loss=0.0`**, **`step0_raw_grad_max=0.0`**, **`wd0_leaks=[]`**. |
| **E** | **P0-6** | P0 | [scripts/build_external_manifests.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/scripts/build_external_manifests.py), [run_benchmark.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/skills/zsad-benchmark/scripts/run_benchmark.py), [aggregate_runs.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/skills/zsad-benchmark/scripts/aggregate_runs.py), [src/data.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/data.py) | Runner chỉ là logger stub; `ABLATION_ARMS` lệch flag CLI; thiếu builder manifest `BTAD/MPDD/RSDD` tách khỏi `../ACD-CLIP-Plus`. | Hoàn chỉnh `preflight`, `cuda-gate`, `train`, `eval`, `baseline-eval`, `run-suite`, đồng bộ `ABLATION_ARMS` (`--no-use_protocops`, `--no-use_tta_distill`, `--no-propagate_merged_bg`); `build_external_manifests.py` xuất vào `nextgen_acd_clip/data_manifests/`. Xác minh qua `test_benchmark_runner_smoke_and_external_manifest_builder PASSED`. |
| **F** | — | P0 | [src/config.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/config.py), [src/evaluate.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/evaluate.py), [docs/phase1a_forensic_report.md](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/docs/phase1a_forensic_report.md), [frozen_plan.md](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/frozen_plan.md), [frozen_plan_sha256.json](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/outputs/audit/frozen_plan_sha256.json) | 44 ảnh Medical-6 đã soi ở Phase-1A chưa được tách holdout độc lập. | Ghi cứng `PHASE1A_EXPLORATORY_IMAGE_IDS` (44 ảnh qua `Brain/Liver/Retina`), `evaluate_dataset()` xuất riêng `confirmatory_holdout`, và cập nhật `frozen_plan.md` + `frozen_plan_sha256.json`. |
| **K** | **P1-1, P1-2** | P1 | [sink_safe_pruning.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py), [src/model.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py), [docs/mathematical_proofs.md](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/docs/mathematical_proofs.md) | `scatter_carry_forward_grid` bỏ `x[-1]` (`merged_bg`); Proposition 2 ở `BF16` lệch `0.00958`; chứng minh Toán vượt phạm vi attention cục bộ. | Thêm `propagate_merged_bg_delta` + hỗ trợ `n_bg_clusters=1/4` + `forward_resblock_fp32_attn`; làm rõ giả thiết tiền-LN trên mỗi block trong `mathematical_proofs.md`. Probe 8 (`BF16` Prop.2): **`attn_l1_max=3.876e-6`** (`< 1e-5`). Thêm tie-breaker `1e-3 * salience` trong `score_patches_for_pruning` khắc phục lật top-k trên plateau 3x3 khi folded eval (`test_full_model_end_to_end_folded_eval_parity PASSED`). |
| — | **P1-3** | P1 | [sink_safe_pruning.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py), [query_subspace_dcs.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/query_subspace_dcs.py), [src/model.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py) | 4 sink góc `[0,1,37,38]` trả `0.0`; thiếu chuẩn hóa L2 sau inpaint (`norm=0.5774`); `DWRepConvLoRA 5x5` làm loang sink; `k_up.bias` chết. | Sửa `raw_cnt` trước clamp + `renormalize=True`; bật Pre-Conv Sink Shield (`inpaint_sink_tokens_3x3` trước `DWRepConvLoRA`) + `mask_sinks_in_sparse_attn`; đặt `k_up(..., bias=False)`. Probe 5: **`corner_inpaint_val=1.0`**, **`renorm_l2` in `[0.99999994, 1.0]`**; `test_corner_sink_inpaint_renorm_and_preconv_shield PASSED`. |
| **H, J** | **P1-4** | P1 | [src/train.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py), [src/evaluate.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/evaluate.py) | `BinaryDiceLoss(smooth=1e-5)` triệt tiêu đạo hàm ảnh bình thường xuống `1.39e-10`; `evaluate.py` chỉ báo Micro pooled lệch Macro của baseline. | `BinaryDiceLoss(smooth=1.0)` tính trên `float32`; `evaluate_dataset` báo song song **Per-Class Macro** (mặc định chính khớp `ACD-CLIP-Plus`) và **Pooled Micro**. Probe 9 (`FP32/FP16/BF16`): **`loss_small=0.333333`**, **`grad_norm_32=1.22e-4`** (`~10^6×` mạnh hơn trước). |
| **G** | **P1-5** | P1 | [src/metrics.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/metrics.py), [src/evaluate.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/evaluate.py), [aggregate_runs.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/skills/zsad-benchmark/scripts/aggregate_runs.py) | `Colon_*` bootstrap treo; thiếu `per_image_pixel_ap` & `Patient/Video Cluster Bootstrap`; `aggregate_runs.py` chưa nối Holm-Bonferroni. | Lưu `.npz` có `per_image_pixel_ap` và `cluster_ids`; thêm `paired_seed_scalar_bootstrap`, `paired_seed_cluster_bootstrap`, `holm_bonferroni_adjust`, `compare_arms`, `decide_frozen_plan_verdict`. Probe 6 cluster counts: **`Brain=777, Liver=10, Retina=15`**. |
| **L** | **P1-6** | P1 | [src/model.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/model.py), [lite_protocops.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/lite_protocops.py), [src/train.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py) | `eval()/train()` mỗi batch TTA làm gập/mở trọng số liên tục; `alpha=0` vẫn cập nhật `lite_protocops`; thiếu `t0_mode="raw_eos_ln"` và `shuffle_delta`. | TTA teacher chạy trong `torch.no_grad()` giữ nguyên train state; `set_protocops_trainable(model, opt, False)` đóng băng hoàn toàn khi `alpha==0`; thêm `t0_mode` & `shuffle_delta`. Xác minh qua `test_step0_zero_drift...` & `test_carry_forward... PASSED`. |
| **M** | **P2-1** | P2 | [.claude/hooks/check_code.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/.claude/hooks/check_code.py), [hooks/check_code.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/hooks/check_code.py), [tests/test_harness_and_hooks.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/tests/test_harness_and_hooks.py), [tests/test_redteam_p0_p1.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/tests/test_redteam_p0_p1.py) | AST hook bị lách bởi `AnnAssign`, alias biến, `**kwargs`, alias `train_test_split`, script không bắt đầu bằng `tune_`, file `test_*.py` ngoài `tests/`; thiếu test cho runner/eval/metrics. | Đồng bộ byte-identical hai hook AST (chặn đủ 6 vector bypass) và thêm 11 Red-Team oracle tests trong `test_redteam_p0_p1.py`. |

---

## 2. Kết Quả Xác Minh Bắt Buộc Sau Chỉnh Sửa Cuối (Observed Verbatim)

### 2.1. Kiểm Tra Toàn Vẹn Reference Baseline & AST Hooks
- **Snapshot Baseline (`ACD-CLIP-Plus`):**
  ```text
  PASS: 23 executable sources and supporting evidence unchanged
  SNAPSHOT_EXIT=0
  ```
- **AST Compliance Hooks (cả `.claude/hooks/check_code.py` và `hooks/check_code.py`):**
  ```text
  CLAUDE_HOOK_EXIT=0
  HOOKS_EXIT=0
  SHA256(.claude/hooks/check_code.py) = 88C1406A13233D1DDE69AE2C966B6A091C2846D916D83B0A3677362F1798520D
  SHA256(hooks/check_code.py)         = 88C1406A13233D1DDE69AE2C966B6A091C2846D916D83B0A3677362F1798520D
  ```

### 2.2. Full `pytest` Suite (`24 / 24 PASSED`, `0 failed`, `0 skipped`, `791.53s` CPU)
Lệnh thực thi: `nextgen_acd_clip\.venv\Scripts\python.exe -m pytest d:\Documents\OU-TongHop-Project\ACD-CLIP++\nextgen_acd_clip\tests -v`

```text
nextgen_acd_clip/tests/test_harness_and_hooks.py::test_claude_and_agents_under_200_lines PASSED [  4%]
nextgen_acd_clip/tests/test_harness_and_hooks.py::test_ast_hook_clean_on_all_nextgen_sources PASSED [  8%]
nextgen_acd_clip/tests/test_harness_and_hooks.py::test_dual_hooks_byte_identical PASSED [ 12%]
nextgen_acd_clip/tests/test_harness_and_hooks.py::test_ast_hook_blocks_violations PASSED [ 16%]
nextgen_acd_clip/tests/test_harness_and_hooks.py::test_reference_acd_clip_plus_unmodified PASSED [ 20%]
nextgen_acd_clip/tests/test_m1_parity.py::test_dw_rep_conv_lora_reparameterization_parity PASSED [ 25%]
nextgen_acd_clip/tests/test_m1_parity.py::test_clip_anchored_head_and_factorized_k_parity PASSED [ 29%]
nextgen_acd_clip/tests/test_m1_parity.py::test_full_model_end_to_end_folded_eval_parity PASSED [ 33%]
nextgen_acd_clip/tests/test_m2_protocops.py::test_zero_text_encoder_calls_after_precaching PASSED [ 37%]
nextgen_acd_clip/tests/test_m2_protocops.py::test_lite_protocops_sink_immunity PASSED [ 41%]
nextgen_acd_clip/tests/test_m3_sink_and_prop2.py::test_proposition2_proportional_bias_on_real_vit_block PASSED [ 45%]
nextgen_acd_clip/tests/test_m3_sink_and_prop2.py::test_zero_sink_token_leakage_in_seg_and_det PASSED [ 50%]
nextgen_acd_clip/tests/test_m4_backward_and_familysafe.py::test_real_batch_backward_zero_origin_familysafe_and_tta_distill PASSED [ 54%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_checkpoint_size_contract_and_resume_parity PASSED [ 58%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_stale_folded_eval_load_state_dict_parity PASSED [ 62%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_scale_adaptive_decoder_gradients_and_area_monotonicity PASSED [ 66%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_pro_oracles_and_speed_benchmark PASSED [ 70%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_macro_vs_pooled_exact_accumulator_and_holdout PASSED [ 75%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_single_class_bootstrap_cluster_bootstrap_and_aggregate PASSED [ 79%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_corner_sink_inpaint_renorm_and_preconv_shield PASSED [ 83%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_carry_forward_bg_delta_and_bf16_prop2 PASSED [ 87%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_step0_zero_drift_wd0_groups_ball_projection_and_alpha0_freeze PASSED [ 91%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_dice_loss_fp16_bf16_fp32_and_normal_image_grad PASSED [ 95%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_benchmark_runner_smoke_and_external_manifest_builder PASSED [100%]

======================= 24 passed in 791.53s (0:13:11) ========================
```

### 2.3. Kết Quả 9 Live Probes Read-Only (Sau Chỉnh Sửa Cuối)
```json
{
  "probe1_pro": {
    "pro_perfect": 1.0,
    "pro_inverted": 0.0,
    "pro_tie": 0.15000000000000002,
    "pro_20": 0.15159140349052294,
    "sec_20": 0.2092
  },
  "probe2_ckpt": {
    "saved_mb": 3.9042,
    "n_tensors": 103,
    "leaked_keys": 0,
    "breakdown": {
      "dw_rep_conv_lora": 103152,
      "clip_anchored_heads": 344064,
      "task_layer_norms": 9216,
      "compact_qk_and_dcs": 509580,
      "lite_protocops": 49264,
      "scale_decoder_gate": 2,
      "total_trainable": 1015278,
      "active_requires_grad": 1015278
    }
  },
  "probe3_stale_fold": {
    "seg_max_diff": 0.0,
    "det_max_diff": 0.0
  },
  "probe4_decoder": {
    "grad_raw_scale": 3.692613245220855e-05,
    "grad_bias": 0.00027672122814692557,
    "w_fine_1pct": 0.838111,
    "w_fine_1pct_10x": 0.838111,
    "amp_invariance_diff": 0.0,
    "w_fine_16pct": 0.080957
  },
  "probe5_corner_sink": {
    "corner_inpaint_val": 1.0,
    "renorm_l2_min": 0.9999999403953552,
    "renorm_l2_max": 1.0
  },
  "probe6_bootstrap": {
    "colon_status": "SINGLE_CLASS_NA",
    "colon_sec": 0.000217,
    "cluster_counts": {
      "Brain": 777,
      "Liver": 10,
      "Retina": 15
    }
  },
  "probe7_anchor": {
    "step0_loss": 0.0,
    "step0_raw_grad_max": 0.0,
    "wd0_leaks": []
  },
  "probe8_bf16_prop2": {
    "attn_l1_max": 3.875698894262314e-06
  },
  "probe9_dice": {
    "fp32": { "loss_small_exact_third": 0.333333, "loss_32": 0.998051, "grad_norm_32": 0.0001215948723256588 },
    "fp16": { "loss_small_exact_third": 0.333333, "loss_32": 0.998051, "grad_norm_32": 0.0001220703125 },
    "bf16": { "loss_small_exact_third": 0.333333, "loss_32": 0.998051, "grad_norm_32": 0.00012159347534179688 }
  }
}
```

---

## 3. Checklist Chạy Thực Nghiệm Trên Modal GPU (Bước Tiếp Theo)

Môi trường cục bộ không có CUDA GPU nên hiệu năng CUDA thực tế chưa đo. Khi lên Modal GPU (khuyến nghị L4 / A10G / A100 24–40 GB), chạy lần lượt:

1. **Preflight dữ liệu & SHA CLIP:**
   ```bash
   python skills/zsad-benchmark/scripts/run_benchmark.py preflight --datasets VisA MVTec Brain Liver Retina Colon_clinicDB Colon_colonDB Colon_Kvasir
   ```
   *(Nếu có dữ liệu ngoài `BTAD/MPDD/RSDD`, chạy thêm `python scripts/build_external_manifests.py --datasets BTAD MPDD RSDD` trước.)*
2. **CUDA Efficiency Gate (đo tốc độ & peak VRAM tại batch $\ge 4$ so với `ACD-CLIP-Plus A15`):**
   ```bash
   python skills/zsad-benchmark/scripts/run_benchmark.py cuda-gate --batch_sizes 4 8 --warmup 2 --iters 10
   ```
   Kiểm tra `speedup >= 1.5x` và VRAM gọn trong 24 GiB trước khi mở full ablation.
3. **Phase 3 Dev & Ablation (`VisA` / `MVTec` $\leftrightarrow$ Industrial Dev):**
   ```bash
   python skills/zsad-benchmark/scripts/run_benchmark.py run-suite --source VisA --targets MVTec --arms A1_subspace A2_protocops A3_sink_sparse A4_dual_kernel A5_full --seeds 42 43 44 --epochs 15 --batch_size 6
   ```
4. **Locked Medical-6 Confirmatory Eval & Tổng Hợp Thống Kê:**
   ```bash
   python skills/zsad-benchmark/scripts/aggregate_runs.py --runs_path outputs/results/runs.jsonl --out_dir outputs/results/tables
   ```
