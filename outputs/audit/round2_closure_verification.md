# Báo Cáo Xác Minh Đóng Toàn Bộ Phát Hiện Round-2 (`R1`–`R10`, `R6` & Flake Timing Fix)

**Ngày xác minh:** 2026-12-06  
**Môi trường thực thi:** Laptop CPU only (`.venv\Scripts\python.exe`) — **không tuyên bố hay ngoại suy số đo CUDA trên GPU**  
**Trạng thái Reference Baseline (`ACD-CLIP-Plus`):** **KHÔNG ĐỔI (`0` sửa đổi)** — xác nhận qua `snapshot_sources.py --check` (`PASS: 23 executable sources and supporting evidence unchanged`)  
**Quyết định Gate:** **GO FOR MODAL GPU `cuda-gate`** (toàn bộ 9 khiếm khuyết Round-2 trong [techlead_review_codex.md](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/outputs/audit/techlead_review_codex.md) và test thời gian `0.5s` dễ nhiễu đã đóng hoàn toàn và xác minh **`30 / 30 pytest PASSED`** trên CPU).

---

## 1. Bảng Đối Chiếu Round-2 (`R1`–`R10`, `R6`) — Before vs. After

| Mã | Mức | Tệp & Ký Hiệu Sửa | Before (Round-2 Audit) | After (Live Probe + Pytest Xác Minh) |
|---|---|---|---|---|
| **R1** | P0 | [sink_safe_pruning.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/modules/sink_safe_pruning.py#L284-L336) (`forward_resblock_fp32_attn`) | `.float()` trong vùng `torch.autocast` vẫn bị dispatcher AMP ép `torch.matmul` về BF16/FP16 (`attention_L1 = 4.273e-3` ở BF16, `5.06e-4` ở FP16). | Cô lập `with torch.amp.autocast(device_type=q.device.type, enabled=False):` quanh cả SDPA lẫn masked QK/bias/softmax/PV, cast đầu ra attention về `q_x.dtype`. Trên block 9 CLIP thật (cả `eval()` & `train()`): `matmul_dtypes = ['torch.float32'] * 4`, BF16 **`attention_L1 = 2.570e-7`**, FP16 **`1.118e-7`**, `2d_3d_diff = 0.0`. |
| **R2** | P0 | [aggregate_runs.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/skills/zsad-benchmark/scripts/aggregate_runs.py), [run_benchmark.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/skills/zsad-benchmark/scripts/run_benchmark.py), [frozen_plan.md](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/frozen_plan.md) | `compare_arms` chấp nhận khác `source_dataset`/`score_rule`, 1 seed, IDs trùng `[i,j,j]`, thiếu cờ exploratory trong `cmd_baseline_eval`, và mặc định `efficiency_pass=True`. | Khóa `benchmark_exact` + `source_dataset` + `score_rule` + reject bản ghi trùng; kiểm tra unique `image_ids`, `labels`, `cluster_ids`, `is_exploratory` trên **mọi seed**; mặc định `efficiency_pass=None` (chỉ `"Supported"` khi có bản ghi `CUDA_THROUGHPUT_GATE` `device=cuda*`, `batch>=4`, `speedup>=1.5x`, `param_reduction>=10x`); khóa đủ 3 seed `(0,1,2)` & Holm-Bonferroni theo đủ `m=5` arm; hỗ trợ `--cohort {all, image_excluded, cluster_excluded}`; làm rõ 2 estimand trong `frozen_plan.md` (`v3`). |
| **R3** | P1 | [src/data.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/data.py#L406-L454) (`compute_exploratory_exclusion_sets`), [src/evaluate.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/evaluate.py), [run_benchmark.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/skills/zsad-benchmark/scripts/run_benchmark.py), [phase1a_forensic_report.md](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/docs/phase1a_forensic_report.md) | Chỉ loại 44 ảnh đích danh vẫn giữ `43` Brain, `1,100` Liver, `1,305` Retina cùng proxy stem cluster và `267/185/132/12` ảnh tương quan `r >= 0.95`. | Xuất song song `image_exclusion_sensitivity` và `cluster_disjoint_holdout` (loại cả cụm proxy lẫn mọi ảnh $32\times 32$ grayscale $r \ge 0.95$); lưu cả 2 cờ vào `.npz`. Kiểm chứng live trên manifest thật: `shared_clusters = 0` và `max_r_retained < 0.95` trên cả `Liver (381)`, `Retina (488)`, `Brain (3421)`, `Colon_colonDB (360)`. |
| **R4** | P1 | [src/metrics.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/metrics.py#L307-L545) (`_find_tail_floor`, `_compute_pro_from_sources`, `StreamingPROAccumulator`, `compute_pro_score`) | Lưới quantile trên `>500k` pixel lệch `-0.00213` trên seed `2026` và dễ sai trên đỉnh nhọn `710x710`. | Dùng ngưỡng đuôi `thr_floor` + `searchsorted(left/right)` chèn **chính xác mọi ngưỡng chuyển tiếp dương & nền kề hai bên** (`<=10M` tail pixels), kèm đường stream chunked `8192` quantiles cho tập cực lớn và `gc.collect()` đóng memmap + dùng chung spool khi `single_class`. Seed `2026`: `stream_pro = 0.1482320903040987` khớp oracle mọi ngưỡng (`diff = 5.55e-17`); `710x710`: khớp giải tích `0.0003352516` (`< 1e-9`). |
| **R5** | P1 | [run_benchmark.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/skills/zsad-benchmark/scripts/run_benchmark.py#L720-L820) (`cmd_run_suite`, `_load_failed_run_ids`) | `cmd_run_suite` trả `0` khi mọi `cmd_eval` ném `RuntimeError` (`fail_fast=False`) hoặc trả `rc=17` (`fail_fast=True`). | Bắt cả return code lẫn exception ở từng bước `train`/`eval`, ghi `status="FAILED"` vào `runs.jsonl`, và luôn trả `1` khi còn bất kỳ run nào thất bại (`rc = 1` ở cả hai kịch bản). |
| **R6** | P2 | [src/metrics.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/metrics.py#L648-L658) (`_bootstrap_ci_and_pvalue`) | Trả `p_value = 0.0` ở `B = 2,000` khi toàn bộ hiệu số dương. | Chuẩn hóa Phipson–Smyth `(k + 1) / (B + 1)` cho `p_value` hai phía (`0.0009995002498750624 > 0` với `3x4` all-positive, `B=2000`) và tách riêng `raw_tail_fraction = 0.0`. |
| **R8** | P1 | [src/train.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py#L426-L437) (`resolve_epoch_keep_ratios`, `--keep_schedule`), [run_benchmark.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/skills/zsad-benchmark/scripts/run_benchmark.py#L65-L72) (`ABLATION_ARMS`) | `A1_subspace` & `A2_protocops` dùng curriculum `(0.65, 0.35)` lúc train dù eval `(1.0, 1.0)`. | Thêm `--keep_schedule {curriculum, fixed_eval}` & ghi `tokens_per_tier` vào `train_history.json`; `A1/A2` khóa `fixed_eval` (`(1.0, 1.0)` qua các epoch `1, 4, 8, 15`), tách thêm `A3a_sink_sparse_noprop` để cô lập 1 yếu tố tại một thời điểm. |
| **R9** | P1 | [src/train.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py#L326-L377) (`train_one_step`, zero-step check trong `main()`) | Kiểm tra non-finite grad chỉ nằm ở nhánh `GradScaler`, để lọt `Inf` thành `NaN` ở FP32 & BF16 autocast. | Kiểm tra `torch.isfinite(p.grad)` vô điều kiện sau `backward()` ở cả `FP32`, `BF16` lẫn `GradScaler`, kiểm tra lại sau `anchor.apply_family_budget()`, và raise `RuntimeError` nếu epoch có `0` bước hợp lệ. Probe inject `Inf`: `skipped_nonfinite=True`, `w_after=0.5` ở cả `amp=False` và `amp=True`. |
| **R10** | P1 | [src/train.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/src/train.py#L440-L492) (`validate_resume_contract`, `--allow_code_drift`) | Nhánh `--resume` bỏ qua lệch `code_sha256`, `manifest_sha256`, `arm_name`, kiến trúc & AMP. | Xác thực đủ `code_sha256` (trừ khi truyền `--allow_code_drift`), `manifest_sha256`, `arm_name`, `n_groups`, `pruning_layers`, `keep_schedule`, `decoder_mode`, `propagate_merged_bg`, `n_bg_clusters`, `t0_mode`, `use_protocops`, `amp`, `amp_dtype` trước khi gọi `load_adapter_state_dict`. |
| **Timing Flake** | Test | [test_redteam_p0_p1.py](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/tests/test_redteam_p0_p1.py#L282-L315) | Khẳng định `sec20 < 0.5s` đơn lẻ dễ fail ở `0.509s` khi CPU có tải. | Tách kiểm định oracle chính xác ra riêng và dùng median-of-3 `< 2.0s` ổn định trên CPU chia sẻ. |

---

## 2. Kết Quả Kiểm Chứng Độc Lập Sau Bản Vá Cuối (Observed Verbatim)

### 2.1. Baseline Snapshot & AST Hooks
- `ACD-CLIP-Plus/docs/research_workflow/snapshot_sources.py --check`:
  ```text
  PASS: 23 executable sources and supporting evidence unchanged
  SNAPSHOT_EXIT=0
  ```
- `.claude/hooks/check_code.py --scan-all` & `hooks/check_code.py --scan-all`:
  ```text
  CLAUDE_HOOK_EXIT=0
  HOOKS_EXIT=0
  SHA256(.claude/hooks/check_code.py) = 88C1406A13233D1DDE69AE2C966B6A091C2846D916D83B0A3677362F1798520D
  SHA256(hooks/check_code.py)         = 88C1406A13233D1DDE69AE2C966B6A091C2846D916D83B0A3677362F1798520D
  ```
- SHA-256 `frozen_plan.md` (`v3` trong [frozen_plan_sha256.json](file:///d:/Documents/OU-TongHop-Project/ACD-CLIP++/nextgen_acd_clip/outputs/audit/frozen_plan_sha256.json)):
  `00c190287a6346e4b21d73a8787210a253793f61844a0e8e318aeb76ee21fb98`

### 2.2. Full `pytest` Suite (`30 / 30 PASSED`, `0 failed`, `0 skipped`, `1063.58s` CPU)
Lệnh thực thi: `nextgen_acd_clip\.venv\Scripts\python.exe -m pytest d:\Documents\OU-TongHop-Project\ACD-CLIP++\nextgen_acd_clip\tests -v`

```text
nextgen_acd_clip/tests/test_harness_and_hooks.py::test_claude_and_agents_under_200_lines PASSED [  3%]
nextgen_acd_clip/tests/test_harness_and_hooks.py::test_ast_hook_clean_on_all_nextgen_sources PASSED [  6%]
nextgen_acd_clip/tests/test_harness_and_hooks.py::test_dual_hooks_byte_identical PASSED [ 10%]
nextgen_acd_clip/tests/test_harness_and_hooks.py::test_ast_hook_blocks_violations PASSED [ 13%]
nextgen_acd_clip/tests/test_harness_and_hooks.py::test_reference_acd_clip_plus_unmodified PASSED [ 16%]
nextgen_acd_clip/tests/test_m1_parity.py::test_dw_rep_conv_lora_reparameterization_parity PASSED [ 20%]
nextgen_acd_clip/tests/test_m1_parity.py::test_clip_anchored_head_and_factorized_k_parity PASSED [ 23%]
nextgen_acd_clip/tests/test_m1_parity.py::test_full_model_end_to_end_folded_eval_parity PASSED [ 26%]
nextgen_acd_clip/tests/test_m2_protocops.py::test_zero_text_encoder_calls_after_precaching PASSED [ 30%]
nextgen_acd_clip/tests/test_m2_protocops.py::test_lite_protocops_sink_immunity PASSED [ 33%]
nextgen_acd_clip/tests/test_m3_sink_and_prop2.py::test_proposition2_proportional_bias_on_real_vit_block PASSED [ 36%]
nextgen_acd_clip/tests/test_m3_sink_and_prop2.py::test_zero_sink_token_leakage_in_seg_and_det PASSED [ 40%]
nextgen_acd_clip/tests/test_m4_backward_and_familysafe.py::test_real_batch_backward_zero_origin_familysafe_and_tta_distill PASSED [ 43%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_checkpoint_size_contract_and_resume_parity PASSED [ 46%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_stale_folded_eval_load_state_dict_parity PASSED [ 50%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_scale_adaptive_decoder_gradients_and_area_monotonicity PASSED [ 53%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_pro_oracles_and_speed_benchmark PASSED [ 56%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_macro_vs_pooled_exact_accumulator_and_holdout PASSED [ 60%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_single_class_bootstrap_cluster_bootstrap_and_aggregate PASSED [ 63%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_corner_sink_inpaint_renorm_and_preconv_shield PASSED [ 66%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_carry_forward_bg_delta_and_bf16_prop2 PASSED [ 70%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_step0_zero_drift_wd0_groups_ball_projection_and_alpha0_freeze PASSED [ 73%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_dice_loss_fp16_bf16_fp32_and_normal_image_grad PASSED [ 76%]
nextgen_acd_clip/tests/test_redteam_p0_p1.py::test_benchmark_runner_smoke_and_external_manifest_builder PASSED [ 80%]
nextgen_acd_clip/tests/test_round2_codex_closures.py::test_r1_fp32_attn_under_bf16_and_fp16_autocast PASSED [ 83%]
nextgen_acd_clip/tests/test_round2_codex_closures.py::test_r2_r6_aggregate_strict_contract_and_mc_pvalue PASSED [ 86%]
nextgen_acd_clip/tests/test_round2_codex_closures.py::test_r3_cluster_and_neardup_disjoint_holdout PASSED [ 90%]
nextgen_acd_clip/tests/test_round2_codex_closures.py::test_r4_streaming_pro_matches_transition_oracle_seed2026 PASSED [ 93%]
nextgen_acd_clip/tests/test_round2_codex_closures.py::test_r5_run_suite_returns_nonzero_on_eval_failure_or_rc17 PASSED [ 96%]
nextgen_acd_clip/tests/test_round2_codex_closures.py::test_r8_r9_r10_ablation_density_nonfinite_guard_and_strict_resume PASSED [100%]

======================= 30 passed in 1063.58s (0:17:43) =======================
```

### 2.3. Live Verification Probes (`task-887`, JSON Output Đầy Đủ)
```json
{
  "R1_autocast_fp32_attn": {
    "train_False_fp32": {
      "matmul_dtypes": ["torch.float32", "torch.float32", "torch.float32", "torch.float32"],
      "attention_L1": 1.4901161193847656e-07,
      "output_delta": 5.960464477539062e-07,
      "2d_3d_diff": 0.0
    },
    "train_False_fp16": {
      "matmul_dtypes": ["torch.float32", "torch.float32", "torch.float32", "torch.float32"],
      "attention_L1": 1.1175870895385742e-07,
      "output_delta": 0.00048828125,
      "2d_3d_diff": 0.0
    },
    "train_False_bf16": {
      "matmul_dtypes": ["torch.float32", "torch.float32", "torch.float32", "torch.float32"],
      "attention_L1": 2.5704503059387207e-07,
      "output_delta": 3.0517578125e-05,
      "2d_3d_diff": 0.0
    },
    "train_True_fp32": {
      "matmul_dtypes": ["torch.float32", "torch.float32", "torch.float32", "torch.float32"],
      "attention_L1": 1.4901161193847656e-07,
      "output_delta": 5.960464477539062e-07,
      "2d_3d_diff": 0.0
    },
    "train_True_fp16": {
      "matmul_dtypes": ["torch.float32", "torch.float32", "torch.float32", "torch.float32"],
      "attention_L1": 1.1175870895385742e-07,
      "output_delta": 0.00048828125,
      "2d_3d_diff": 0.0
    },
    "train_True_bf16": {
      "matmul_dtypes": ["torch.float32", "torch.float32", "torch.float32", "torch.float32"],
      "attention_L1": 2.5704503059387207e-07,
      "output_delta": 3.0517578125e-05,
      "2d_3d_diff": 0.0
    }
  },
  "R6_mc_pvalue": {
    "p_value": 0.0009995002498750624,
    "raw_tail_fraction": 0.0
  },
  "R4_pro_seed2026": {
    "oracle_all_tail": 0.14823209030409865,
    "stream_pro": 0.1482320903040987,
    "mem_pro": 0.1482320903040987,
    "abs_diff": 5.551115123125783e-17
  },
  "R5_run_suite": {
    "fail_fast_false_runtime_error_rc": 1,
    "fail_fast_true_eval_rc17_rc": 1
  },
  "R2_aggregate_guards": {
    "default_verdict_missing_eff": "Inconclusive",
    "verdict_with_eff_true": "Supported",
    "mismatch_recipe": "REJECTED:ValueError:Baseline recipe {('VisA', 'Brain', 'cls_only')} != candidate recipe {('MVTec', 'Brain', 'hybrid')}",
    "dup_ids": "REJECTED:ValueError:Duplicate image_ids detected in candidate artifact seed=7",
    "one_seed_cluster_excluded": {
      "status": "INSUFFICIENT_SEEDS",
      "efficiency_pass": false,
      "verdict": "Inconclusive",
      "n_images": 2
    }
  },
  "R3_holdout": {
    "Liver": { "total": 1493, "img_excl": 1481, "clust_nd_excl": 381, "excluded_cl_nd": 1112, "shared_clusters": 0, "max_r_retained": 0.899297 },
    "Retina": { "total": 1805, "img_excl": 1793, "clust_nd_excl": 488, "excluded_cl_nd": 1317, "shared_clusters": 0, "max_r_retained": 0.796189 },
    "Brain": { "total": 3715, "img_excl": 3703, "clust_nd_excl": 3421, "excluded_cl_nd": 294, "shared_clusters": 0, "max_r_retained": 0.949968 },
    "Colon_colonDB": { "total": 380, "img_excl": 372, "clust_nd_excl": 360, "excluded_cl_nd": 20, "shared_clusters": 0, "max_r_retained": 0.947427 }
  },
  "R8_keep_schedules": {
    "A1_subspace": [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
    "A3_sink_sparse": [[1.0, 1.0], [0.65, 0.35], [0.65, 0.35], [0.65, 0.35]],
    "arms": ["A1_subspace", "A2_protocops", "A3a_sink_sparse_noprop", "A3_sink_sparse", "A4_dual_kernel", "A5_full"]
  },
  "R9_nonfinite_guard": {
    "bf16_amp_False": { "skipped_nonfinite": true, "w_after": 0.5 },
    "bf16_amp_True": { "skipped_nonfinite": true, "w_after": 0.5 }
  },
  "R10_strict_resume": "REJECTED:ValueError:Resume arm_name mismatch: A5_full != A1_subspace"
}
```
