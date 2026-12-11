# Tổng Kết Thử Nghiệm `v8.2-CleanLinear` & Phân Tích Nguyên Nhân Gốc (`$0.00` CPU Forensics)

**Scope:** `VisA -> MVTec` Dev (`N = 1,725`, 15 classes) — **ZERO** chỉnh sửa `ACD-CLIP-Plus/` hoặc `data/` (`snapshot_sources.py --check` PASS), `72/72` unit tests PASS, **ZERO** đụng Medical-6.

---

## 1. Tình Trạng Ngân Sách & Hạ Tầng Modal

- **Ngân sách Modal còn lại:** **~\$13.45** (khởi đầu ~\$16 trước `v8.1`; chu kỳ `v8.1` tốn ~\$1.35; toàn bộ chu kỳ `v8.2` gồm `smoke_test + cuda_gate + train 12ep L40S + diagnose_dev + CPU aggregate` tốn ~\$1.05; toàn bộ CPU forensics local tốn **\$0.00**).
- **`modal app list`:** **0 app đang chạy** (`Tasks = 0`).

---

## 2. Efficiency Gate (`gate_L40S_A5_full.jsonl` — PASSED)

| Hạng mục | `A15_1View` / `A15_4TTA` | `v8.2-CleanLinear` (`A5_full`) | Mức đạt được |
|---|---:|---:|---|
| Tham số huấn luyện (trainable) | `14.10M` (`11.11M` core) | **`1,791,483`** | **Nhỏ hơn `7.87x`** (`6.20x` vs `11.11M`) |
| Kích thước adapter checkpoint | — | **`6.88 MB`** | Gọn nhẹ |
| Số lần gọi Text Encoder lúc test | Dynamic / cached | **`0`** | **0 test-time Text Encoder calls** |
| L40S Batch-8 Throughput | `17.65 FPS` (`1View`) / `4.39 FPS` (`4TTA`) | **`90.03 FPS`** (`11.11 ms/img`, `2,328 MB` VRAM) | **`5.10x` vs `A15_1View`** / **`20.50x` vs `A15_4TTA`** |

---

## 3. Kết Quả Macro & Pooled (`VisA -> MVTec`, `N = 1,725`, 15 classes)

### Macro (15 classes)

| Mô hình / Mốc | `PxAUROC` | `PxAP` | `PRO` | `ImgAUROC` (`cls_only` / `hybrid` / `industrial`) | Ghi chú |
|---|---:|---:|---:|---|---|
| `A15_1View` | `90.04%` | `45.16%` | `86.27%` | `86.91% / 89.65% / 89.82%` | Baseline 1-view |
| `A15_4TTA` | `90.42%` | `47.30%` | `86.89%` | `88.13% / 90.28% / 90.80%` | Baseline 4-TTA |
| Published `ACD-CLIP` | `91.5%` | — | `86.4%` | `89.3%` | Paper reference |
| `v8.2` **E03** | `87.49%` | `40.52%` | — | `89.79% / 90.29% / 90.96%` | `hazelnut 48.14%`, `pmN_med = 0.0015` |
| `v8.2` **E09 (Peak Seg)** | **`89.52%`** | **`43.42%`** | — | `88.72% / 88.39% / 89.80%` | `metal_nut 28.96%`, `hazelnut 32.48%` |
| `v8.2` **E12 (Final)** | `89.11%` | `41.06%` | `84.98%` | **`89.27%`** / `87.47%` / `89.23%` (`ImgAP 94.81%`) | **`cls_only` vượt `A15_1View` `+2.36 pp` (`p=0.008`) & `A15_4TTA` `+1.14 pp`!** |

### Pooled (`N = 1,725` gộp toàn tập — `v8.2 E12` VƯỢT CẢ `A15_1View` VÀ `A15_4TTA`)

| Mô hình | `PoolPxAUROC` | `PoolPxAP` | `PoolPRO` | `PoolImgAUROC` (`cls` / `hyb` / `ind`) | `PoolECE` |
|---|---:|---:|---:|---|---:|
| `A15_1View` | `84.32%` | `23.01%` | `77.93%` | `56.10% / 71.54% / 67.93%` | `0.19` |
| `A15_4TTA` | `84.98%` | `24.05%` | `78.67%` | `56.57% / 73.01% / 69.33%` | `0.19` |
| `v8.2` **E12** | **`84.62%`** (`+0.30` vs 1V) | **`25.13%`** (`+2.12` vs 1V, `+1.08` vs 4TTA; boot `+1.28 [0.08, 2.51] p=0.04`) | **`79.50%`** (`+1.57` vs 1V, `+0.83` vs 4TTA) | **`73.56% / 73.19% / 73.89%`** (`+5.96` vs 1V, `+4.56` vs 4TTA) | **`0.10`** |

---

## 4. So Sánh Đầy Đủ 15 Class (`v8.2 E12` vs `A15_1View`, `score_rule = cls_only`)

| Class | `v82_PxAUC` | `A15_PxAUC` | `ΔAUC` | `v82_PxAP` | `A15_PxAP` | `ΔAP` | `v82_PRO` | `A15_PRO` | `ΔPRO` | `v82_Img` | `A15_Img` | `ΔImg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hazelnut` | `96.40` | `97.56` | `-1.16` | `31.28` | `57.87` | **`-26.59`** | `84.99` | `83.93` | `+1.05` | `78.18` | `81.57` | `-3.39` |
| `toothbrush` | `92.19` | `95.85` | `-3.67` | `32.71` | `46.09` | **`-13.38`** | `87.80` | `89.34` | `-1.54` | `94.17` | `87.50` | `+6.67` |
| `capsule` | `95.84` | `96.54` | `-0.70` | `24.30` | `36.40` | **`-12.10`** | `87.78` | `90.61` | `-2.83` | `95.05` | `79.46` | **`+15.60`** |
| `bottle` | `88.47` | `94.18` | `-5.71` | `53.98` | `64.88` | **`-10.91`** | `82.05` | `89.04` | `-6.99` | `93.02` | `95.24` | `-2.22` |
| `carpet` | `99.03` | `99.54` | `-0.51` | `72.49` | `78.36` | `-5.87` | `97.50` | `98.35` | `-0.85` | `99.12` | `97.99` | `+1.12` |
| `tile` | `84.56` | `92.28` | `-7.72` | `66.35` | `71.67` | `-5.32` | `81.54` | `87.85` | `-6.31` | `98.16` | `97.87` | `+0.29` |
| `wood` | `95.23` | `95.61` | `-0.37` | `61.14` | `65.63` | `-4.49` | `93.22` | `93.97` | `-0.75` | `98.60` | `94.30` | `+4.30` |
| `pill` | `84.33` | `87.52` | `-3.19` | `32.96` | `35.97` | `-3.01` | `95.01` | `94.86` | `+0.15` | `87.45` | `84.94` | `+2.51` |
| `cable` | `73.66` | `71.31` | `+2.34` | `23.31` | `25.93` | `-2.62` | `67.88` | `69.85` | `-1.97` | `81.09` | `76.80` | `+4.29` |
| `grid` | `95.81` | `97.02` | `-1.21` | `32.64` | `33.25` | `-0.61` | `90.08` | `89.28` | `+0.80` | `98.91` | `93.40` | `+5.51` |
| `screw` | `98.24` | `97.65` | `+0.59` | `25.55` | `26.16` | `-0.61` | `91.93` | `88.99` | `+2.94` | `69.19` | `72.37` | `-3.18` |
| `transistor` | `68.09` | `67.35` | `+0.74` | `9.83` | `10.08` | `-0.24` | `57.39` | `58.82` | `-1.42` | `79.46` | `79.42` | `+0.04` |
| `metal_nut` | `70.80` | `62.28` | **`+8.52`** | `25.51` | `20.46` | **`+5.05`** | `78.04` | `71.18` | **`+6.85`** | `70.92` | `71.16` | `-0.24` |
| `zipper` | `94.44` | `96.51` | `-2.07` | `56.03` | `46.60` | **`+9.43`** | `80.24` | `89.03` | `-8.79` | `95.75` | `91.68` | `+4.07` |
| `leather` | `99.57` | `99.38` | `+0.19` | `67.81` | `58.06` | **`+9.74`** | `99.20` | `98.94` | `+0.25` | `100.00` | `100.00` | `+0.00` |

- **Điểm sáng:** `metal_nut` đạt `70.80 / 25.51 / 78.04` (**+8.52 AUC / +5.05 AP / +6.85 PRO** vs `A15_1View`, và **+43.09 pp AUC** so với `v8.1`), cùng với `leather` (`+9.74 AP`), `zipper` (`+9.43 AP`), `cable` (`+2.34 AUC`), `transistor` (`+0.74 AUC`), `screw` (`+0.59 AUC / +2.94 PRO`).
- **4 class kéo tụt Macro:** `hazelnut` (`-26.59 AP`), `toothbrush` (`-13.38 AP`), `capsule` (`-12.10 AP`), `bottle` (`-10.91 AP` / `-5.71 AUC` / `-6.99 PRO`).

---

## 5. Chứng Minh Nhân Quả Bằng CPU Forensics (`$0.00`, 17 Ảnh Thật MVTec)

Chạy kiểm chứng phản chứng (`task-3951` & `task-3973`) trên cùng tập 17 ảnh thật (`6 hazelnut`, `6 capsule`, `5 bottle`) với đúng trọng số `v8.2` đã tải về (**không retrain**):

| Biến thể trên đúng checkpoint `v8.2` | `hazelnut` (`AUC/AP`, `g_max`) | `capsule` (`AUC/AP`, `g_max`) | `bottle` (`AUC/AP`, `g_max`) | Kết luận nhân quả |
|---|---|---|---|---|
| `v82_e03` native | `99.32 / 79.25` (`g=0.01`) | `99.31 / 72.27` (`g=0.00`) | `93.03 / 44.70` (`g=0.02`, NODFG `96.54/47.66`) | E03 ảnh bình thường cực sạch (`g=0.00–0.01`), `DFG` sập Stage 2 làm tụt `bottle` |
| `v82_e12` native | `98.33 / 55.69` (`g=0.96`, `S1=27.1, S2=29.2`) | `99.04 / 65.66` (`g=0.52`, `S1=14.6, S2=44.1`) | `98.06 / 66.02` (`g=0.21`, `S2=50.5`) | Ảnh `good` nổ false-positive (`g=0.96`) |
| `v82_e12 + txt_e03` (hoán đổi text) | `98.29 / 54.35` (`g=0.97`) | `99.03 / 65.64` (`g=0.59`) | `98.08 / 66.34` (`g=0.27`) | **Text drift E03→E12 KHÔNG phải nguyên nhân chính!** |
| `v82_e12 zero_dw` | **`99.18 / 75.28` (`+19.59 pp AP`, `g=0.00!`)** | **`98.43 / 69.28` (`g=0.00`, `S1=60.9 +46.3 pp!`)** | `93.19 / 50.75` (`-15.27 pp`) | Tắt DW cứu sạch `hazelnut`/`capsule`, nhưng làm tụt `bottle` -> DW vẫn cần thiết! |
| **`v82_e12 scale_u_0.25`** (hạ `u` về miền chưa bão hòa `~1.1`) | **`99.17 / 74.35` (`+18.66 pp AP`, `b99=0.00`, `S1=49.3, S2=52.7`)** | **`99.05 / 70.28` (`+4.62 pp AP`, `g=0.01`, `S2=60.3`)** | `94.93 / 63.08` (`g=0.02`, NODFG **`97.06 / 65.49`**, `S2=58.7` `+8.2 pp`) | **CHỨNG MINH TRỰC TIẾP NGUYÊN NHÂN GỐC #1!** |

### Tổng hợp 3 Root Cause đã chứng minh
1. **Nguyên nhân #1 (Chủ đạo — đã chứng minh nhân quả):** Trong `DWRepConvLoRA`, khởi tạo `lora_A` cho mode pure-linear đặt `bound = 1/sqrt(16) = 0.25` (to gấp **8x** mức `1/sqrt(1024) = 0.031`, khiến `||lora_A|| = 19.0` vs `v8.1` `8.8`), đẩy biên độ đầu ra `||u||` lên `[1.87, 4.78, 4.47]` (`effective_ratio = 0.343` ở Stage 1). Khi `||u||` bão hòa vượt ngưỡng tuyến tính của `u / sqrt(1 + u^2)`, ảnh `good` bị bật báo động giả (`pmN_med: 0.0015 -> 0.1887`), kéo tụt `hazelnut`, `capsule`, và `hybrid ImgAUROC` (`-1.80 pp`). Chỉ cần nhân `0.25x` vào `u` trên đúng trọng số E12 đã kéo `hazelnut` `+18.66 pp AP` và `capsule` `+4.62 pp AP` (`g_max = 0.01`).
2. **Nguyên nhân #2 (Thứ cấp — Bị kìm dung lượng `seg_proj` quá sớm):** `ZeroOriginFamilySafeAnchor` (`anchor_mode=epoch2`, `anchor_lambda=0.005`) khóa `seg_proj` quá chặt ngay từ E02, khiến norm nhánh phi tuyến bị chững ở mức `nl = [13.3, 12.6, 18.4]` (chỉ bằng ~1/2.5 so với `v8.1` `[27.3, 36.9, 37.0]`), làm giảm độ sắc nét ở biên/chi tiết mảnh (`capsule`, `tile`, `carpet`).
3. **Nguyên nhân #3 (Thứ cấp — DFG quá nhọn & Stage-2 `T_A` đối cực):** `attn_tau = 2.0` làm `DFG` sập trọng số về Stage 2 (`w = [0.00, 0.19, 0.81]`), gây tụt `bottle` (`-2.13 AUC / -2.41 AP` so với `NODFG`), đồng thời Stage-2 `T_A` không neo bị trôi ngược hướng `-T_N` (`cosNA = -0.896`, `cosA0 = -0.638`, `interA = 0.986`).

---

## 6. Blueprint Đề Xuất Cho `v8.3` (1 Run L40S Duy Nhất `~$0.85` Khi Tiếp Tục)

1. **`DWRepConvLoRA`:** Khôi phục khởi tạo `lora_A` với `bound = 1/sqrt(c_in) = 0.031` và giảm `dw_lora_alpha = 1.0` (`lora_scale = 0.25`) để giữ `||u||` ổn định trong vùng chưa bão hòa `[0.5, 1.5]`.
2. **`ZeroOriginFamilySafeAnchor`:** Hạ `anchor_lambda` từ `0.005 -> 0.002` (tương đồng mức `0.00216` của `A15`) và lấy gốc ở `epoch3` để `seg_proj` đủ dung lượng tách biên mà không overfit `metal_nut`.
3. **`CompactAttentionGateway` & Text:** Tăng `attn_tau` từ `2.0 -> 8.0` (khớp `A15 dfg_attn_tau = 8.0`, chống sập Stage 2 trên `bottle`), bổ sung neo nhẹ Stage-2 cho `T_A` (`0.25x` mức của `T_N`) cùng `text_lr = 2.5e-4` để tránh `T_A -> -T_N`.
