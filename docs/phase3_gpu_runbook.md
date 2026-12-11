# Phase 3 GPU Runbook — Tối ưu Credit \$30 trên Modal (`SparseSub-ProtoCoPS-ACD-CLIP`)

Tài liệu này khóa trọn bộ quy trình **Setup → Gate/Smoke → Training/Testing → Đóng gói & Tải kết quả → Xóa sạch Modal về \$0.00/tháng** với tổng chi phí dự kiến **~\$15–\$19** (dư **~\$11–\$15** đệm trong hạn mức \$30 miễn phí).

> **Nguyên tắc Modal (`per-second billing`):** Mọi lệnh `modal run` chỉ tính tiền đúng số giây container chạy và **tự hủy máy về \$0 ngay khi kết thúc** (KHÔNG dùng `modal deploy` để không bật server chờ). Chỉ Volume lưu trữ tốn \$0.09/GiB/tháng — xóa xong Volume ở Stage 4 là chi phí quay về **\$0.00/tháng**.

---

## 0. Setup máy Windows & Nạp dữ liệu 1 lần duy nhất

Mở PowerShell tại `d:\Documents\OU-TongHop-Project\ACD-CLIP++\nextgen_acd_clip` (`modal` đã được cài sẵn trong `.venv`):

1. **Đăng nhập Modal (khớp màn hình *Create your first app* của Modal):**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   .\.venv\Scripts\python.exe -m modal setup
   ```
   *(Trình duyệt mở ra → bấm Authorize là xong).*

2. **Tạo 2 Modal Volume & đẩy 1 file `med6.tar` (~3.0 GB) đã xác thực:**
   ```powershell
   modal volume create acd-clip-data
   modal volume create acd-clip-outputs
   tar -cf med6.tar -C ..\data MedAD Colon
   modal volume put acd-clip-data med6.tar /med6.tar
   Remove-Item med6.tar
   ```

---

## 1. Stage 0 — Tải Data chính thức, Preflight, `CUDA Gate`, `Smoke Test` & Baseline (~12 phút, < \$0.60)

### 1.1 Tải CLIP, VisA, MVTec AD thật & Checkpoint đối chứng (`A15`, `E09`) trên CPU Modal
- Link MVTec AD đã xác minh (`HTTP 200`, `5,264,982,680 bytes` / `4.90 GiB`): `https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz` (đã đặt mặc định trong `deploy/modal_app.py::ingest`).
- Checkpoint `family_safe_A15.pth` & `acd_clip_local_e09.pth` **CHỈ dùng làm đối chứng (baseline)**, hoàn toàn **không** dùng khởi tạo để train mô hình mới.
```powershell
modal run deploy/modal_app.py::ingest
modal run deploy/modal_app.py::preflight
```
- **Kiểm tra đạt:** `preflight` trả `ok: true` cho **cả 8 tập** (`VisA`, `MVTec`, `Brain`, `Liver`, `Retina`, `Colon_clinicDB`, `Colon_colonDB`, `Colon_Kvasir`) và `0` placeholder.

### 1.2 Cổng tốc độ `CUDA Gate` & Kiểm tra 30 giây `Smoke Test`
```powershell
# Cổng tốc độ & VRAM trên GPU chính L40S ($1.99/h)
modal run deploy/modal_app.py::cuda_gate --arm A5_full --gpu L40S --batch-sizes 4,8

# (Tùy chọn, ~2 phút / ~$0.07) Đo thêm điểm benchmark A100 chuẩn bài báo CVPR/IEEE-TMI
modal run deploy/modal_app.py::cuda_gate --arm A5_full --gpu A100 --batch-sizes 4,8

# Smoke test 30-45s (~$0.03): kiểm tra train AMP BF16 + <10MB ckpt + --resume hoạt động thật trên GPU
modal run deploy/modal_app.py::smoke_test
```
- **Ngưỡng PASS bắt buộc (`cuda_gate`):** `param_reduction_x >= 10.0` (`~13.71x`), `speedup_vs_a15_1view >= 1.50`, `speedup_vs_a15_4tta >= 6.00`, và `speedup_vs_cand_dense > 1.25`. **FAIL thì DỪNG NGAY.**

### 1.3 Chấm bộ đối chứng trên `MVTec` (tự sinh cả `cls_only` + `hybrid` chỉ trong 1 lượt GPU!)
```powershell
modal run deploy/modal_app.py::baseline_eval --baseline A15 --source VisA --targets MVTec
modal run deploy/modal_app.py::baseline_eval --baseline A15 --tta-4view --source VisA --targets MVTec
modal run deploy/modal_app.py::baseline_eval --baseline E09 --source VisA --targets MVTec
```

---

## 2. Stage 1 — Ablation 7 Arm (`Seed 0` trên `VisA -> MVTec`, KHÔNG chạm `Medical-6`, ~\$4.50–\$5.80)

Chạy đủ 7 arm pre-registered ở `Seed 0`, `E*=15`, `batch_size=6`, `BF16`, `L40S` (1 lượt eval GPU tự xuất cả `cls_only` và `hybrid`):

```powershell
# Song song 7 GPU L40S (~35-40 phút wall-clock)
modal run deploy/modal_app.py::stage1_dev_ablation --parallel

# Soi bảng kết quả Stage 1 trước khi chi tiếp Stage 2
modal run deploy/modal_app.py::aggregate --baseline A15_1View --source VisA --target MVTec --score-rule hybrid --required-seeds 0
```
*(Nếu tài khoản hạn chế GPU song song thì thêm `--no-parallel`.)*

### Checklist soi nhanh trước khi qua Stage 2:
- `A1_subspace` giữ parity `<= 1.5 pp` AP so với `A15_1View` dù giảm `13.7x` tham số.
- `A2_protocops > A1_subspace`; `A3_sink_sparse >= A3a_sink_sparse_noprop`; `A4_dual_kernel >= A3`; `A5a_patch_ms >= A4`; `A5_full > A5a` và vượt `A15_1View`.

---

## 3. Stage 2 — Xác nhận 3 Seeds & Chuyển miền 2 Chiều (`VisA <-> MVTec`, ~\$4.00–\$5.50)

### 3.1 Hoàn tất `Seed 1, 2` hướng chính `VisA -> MVTec`
```powershell
modal run deploy/modal_app.py::train_arm --arm A5_full --source VisA --seed 1 --targets MVTec
modal run deploy/modal_app.py::train_arm --arm A5_full --source VisA --seed 2 --targets MVTec
```

### 3.2 Hướng ngược `MVTec -> VisA` (`A5_full`, 3 seeds)
> **Lưu ý chống rò rỉ:** KHÔNG chạy `baseline_eval` mặc định với `--source MVTec --targets VisA` vì `family_safe_A15.pth` được train trên `VisA` (hệ thống đã tự khóa chặn lỗi này).
```powershell
modal run deploy/modal_app.py::train_arm --arm A5_full --source MVTec --seed 0 --targets VisA
modal run deploy/modal_app.py::train_arm --arm A5_full --source MVTec --seed 1 --targets VisA
modal run deploy/modal_app.py::train_arm --arm A5_full --source MVTec --seed 2 --targets VisA
```

### 3.3 Bảng thống kê `VisA -> MVTec` (đủ 3 seeds `0, 1, 2`, `cls_only` & `hybrid`)
```powershell
modal run deploy/modal_app.py::aggregate --baseline A15_1View --source VisA --target MVTec --score-rule cls_only
modal run deploy/modal_app.py::aggregate --baseline A15_1View --source VisA --target MVTec --score-rule hybrid
```

---

## 4. Stage 3 — Mở khóa Đánh giá `Medical-6` (~20–30 phút, ~\$2.50–\$4.00)

Chỉ chạy 1 lần trên các checkpoint `A5_full` đã khóa (`adapter_e15.pth`, seeds `0, 1, 2`) và 3 baseline (nhờ suy diễn `hybrid` 0-GPU nên giảm 50% tiền eval):

```powershell
# Baseline trên Medical-6
modal run deploy/modal_app.py::baseline_eval --baseline A15 --source VisA --targets Brain,Liver,Retina,Colon_clinicDB,Colon_colonDB,Colon_Kvasir
modal run deploy/modal_app.py::baseline_eval --baseline A15 --tta-4view --source VisA --targets Brain,Liver,Retina,Colon_clinicDB,Colon_colonDB,Colon_Kvasir
modal run deploy/modal_app.py::baseline_eval --baseline E09 --source VisA --targets Brain,Liver,Retina,Colon_clinicDB,Colon_colonDB,Colon_Kvasir

# A5_full 3 seeds trên Medical-6
modal run deploy/modal_app.py::eval_arm --arm A5_full --source VisA --seed 0 --targets Brain,Liver,Retina,Colon_clinicDB,Colon_colonDB,Colon_Kvasir
modal run deploy/modal_app.py::eval_arm --arm A5_full --source VisA --seed 1 --targets Brain,Liver,Retina,Colon_clinicDB,Colon_colonDB,Colon_Kvasir
modal run deploy/modal_app.py::eval_arm --arm A5_full --source VisA --seed 2 --targets Brain,Liver,Retina,Colon_clinicDB,Colon_colonDB,Colon_Kvasir
```

### Xuất bảng Bootstrap cho cả 3 Cohort (`all`, `image_excluded`, `cluster_excluded`):
```powershell
foreach ($tgt in @("Brain","Liver","Retina","Colon_clinicDB","Colon_colonDB","Colon_Kvasir")) {
  modal run deploy/modal_app.py::aggregate --baseline A15_1View --source VisA --target $tgt --score-rule cls_only --cohort all
  modal run deploy/modal_app.py::aggregate --baseline A15_1View --source VisA --target $tgt --score-rule cls_only --cohort image_excluded
  modal run deploy/modal_app.py::aggregate --baseline A15_1View --source VisA --target $tgt --score-rule cls_only --cohort cluster_excluded
}
foreach ($tgt in @("Brain","Liver","Retina")) {
  modal run deploy/modal_app.py::aggregate --baseline A15_1View --source VisA --target $tgt --score-rule hybrid --cohort all
  modal run deploy/modal_app.py::aggregate --baseline A15_1View --source VisA --target $tgt --score-rule hybrid --cohort cluster_excluded
}
```

---

## 5. Stage 4 — Đóng gói, Tải kết quả & "Xóa máy" về \$0.00/tháng

### 5.1 Đóng gói gọn (results + bảng + `.npz` + checkpoint cuối & tốt nhất) và tải về máy
```powershell
# Gom tự động (loại bỏ resume_latest.pth và epoch trung gian để file tải về cực gọn ~150-250 MB)
modal run deploy/modal_app.py::package_results

# Tải về thư mục outputs/ trên máy Windows
modal volume get acd-clip-outputs /modal_phase3_bundle.tar.gz outputs/modal_phase3_bundle.tar.gz

# Kiểm tra toàn vẹn file trước khi xóa trên cloud
New-Item -ItemType Directory -Force -Path outputs\modal_phase3 | Out-Null
tar -xzf outputs/modal_phase3_bundle.tar.gz -C outputs/modal_phase3
Get-Content outputs\modal_phase3\results\bundle_manifest.json
```
*(Bắt buộc kiểm tra thấy đủ `runs.jsonl`, `results/tables/`, `predictions/*.npz` và các `adapter_e15.pth` trong `outputs\modal_phase3` rồi mới qua bước xóa bên dưới!)*

### 5.2 "Xóa máy" hoàn toàn khỏi Modal (**\$0.00/tháng**)
```powershell
# Kiểm tra không còn app/container nào đang chạy ngầm
modal app list

# Xóa sạch cả 2 Volume trên Modal
modal volume delete acd-clip-outputs --yes
modal volume delete acd-clip-data --yes

# Xác nhận Volume list trống hoàn toàn
modal volume list
```

---

## 6. Bảng tổng hợp ngân sách trong trần \$30

| Chặng | GPU / CPU | Thời gian ước tính | Chi phí ước tính |
|---|---|---:|---:|
| Stage 0 (`ingest` + `preflight` + `cuda_gate` + `smoke_test` + `baseline_eval` Dev) | CPU + L40S (+ A100 2p) | ~12 phút | ~\$0.45–\$0.65 |
| Stage 1 (7-arm Ablation `Seed 0`, 1-pass GPU + 0-GPU `hybrid`) | L40S | ~35–40 phút | ~\$4.50–\$5.80 |
| Stage 2 (`A5_full` s1, s2 + `MVTec->VisA` 3 seeds + aggregate) | L40S + CPU | ~35–45 phút | ~\$4.50–\$6.00 |
| Stage 3 (`Medical-6`: 3 baselines + 3 seeds `A5_full` + 24 bảng aggregate) | L40S + CPU | ~20–30 phút | ~\$2.50–\$4.00 |
| Stage 4 (`package_results` + `volume delete`) | CPU | ~3 phút | < \$0.05 |
| **Tổng cộng** | | **~1.8 giờ tường** | **~\$12–\$16.50** *(dư ~\$13.5–\$18)* |
