# Scenario B | Thiết kế thí nghiệm, chưa triển khai

## Câu hỏi

Giữ đường pixel B-0 có giúp duy trì điểm Colon và Retina khi bổ sung cơ chế hạn chế trôi sau E1 và cô lập gradient detection? Tách hai giả thuyết. E1 có thể là mốc kém. Detection có thể đang cung cấp giám sát hữu ích cho pixel.

Các số từ references/b0_e20.json, Domain ACD, macro đều. B-0 Med-6 AP 44,61677. Thay riêng Brain 38,44968 bằng 54,60 cho 47,30849, chỉ cao hơn 46,78 khoảng 0,53 điểm. Nếu năm bộ khác cùng giảm trung bình 0,64 điểm thì lợi thế mất. Nếu các bộ khác đứng yên, Brain cần khoảng 51,43 AP. Retina và Liver cũng dưới mốc published. Các số phản thực này không dự báo kết quả huấn luyện. Med-3 hybrid trong tệp là 72,7981 / 76,0068. Không trộn số 72,95 / 76,10 từ nguồn khác. Mức 43,74 tại E12 do người dùng cung cấp, chưa có bản ghi E12 đi kèm tệp E20.

## Ngân sách

Đếm constructor upstream [2685a663](https://github.com/upupmake/ACD-CLIP/blob/2685a6633d5466ff0255733d799ab9ce7b65a59a/model/adapter.py) trên ai1, N=2, hai kernel 3/5, rank 16/8. Không tính CLIP đóng băng. Chỉ khởi tạo adapter gốc, không gọi blur hay forward của upstream.

| Nhóm | Số tham số |
|---|---:|
| Conv-LoRA không gồm fusion |148.480|
| 2 fusion 2048→1024 không bias |4.194.304|
| Mixer ảnh |2.048|
| MLP pixel + LN |922.624|
| MLP detection + LN |922.624|
| Hai DFG |395.784|
| Text LoRA, LN, mixer |53.760|
| Tổng B-0 |6.639.624|
| B-A giữ fusion, thêm 2 log-scale và 2 bias |6.639.628|
| B-B gộp fusion, thêm cùng calibration và 2 vector 768 |2.446.860|

## B-A | Đối chứng chính

Giữ Conv-LoRA, rescale norm, AddWeight, MLP pixel, LN, DFG và text B-0 ở hai stage. Giữ smoothing 7×7 σ=1 và 9×9 σ=1,5 theo Domain ACD. Dùng chung recipe B-0 đã kiểm chứng giữa các arm. Cần truy xuất lịch và optimizer B-0 thực tế trước khi chạy. Không lấy mặc định của repo thay cho chứng cứ run.

1. Sau E1 lưu snapshot FP32. Từ E2 chia visual thành từng stage và nhóm Conv-LoRA + fusion, mixer, MLP pixel + LN, DFG, MLP detection + LN. Chỉ định danh từng tensor một lần. Loại frozen CLIP, text và scalar mới khỏi anchor. Với nhóm f, h = 0,002 (θ − θ₁) / max(‖θ₁‖² / 100, 1) theo src/modules/pillar3_training.py. Bỏ qua nếu gradient task g dưới sàn RMS theo v12 hoặc h bằng 0. Nếu không, cộng h min(1, 0,10 ‖g‖ / ‖h‖) trước optimizer. Ghi tỷ lệ, norm và khoảng cách với E1 theo nhóm. Tích vô hướng với g ≥ 0,90 ‖g‖² trước optimizer. Adam và momentum không bảo đảm tham số ở gần E1. Không suy ra chống trôi Brain từ bất đẳng thức.
2. Giữ MLP detection B-0. Từ E2 ngắt gradient ở đầu vào MLP detection và hai prototype text riêng cho loss detection. Tính d bằng trung bình các patch sau LN và L2 như B-0. Margin mỗi stage bằng exp(s) dᵀ(t_A − t_N) + b, s và b ban đầu bằng 0. Dùng BCE trên margin trung bình, cộng 0,20 lần BCE stage trung bình. Không để loss phụ thay đổi E1 chung. Detection chính bằng 0,5 sigmoid(margin trung bình) + 0,5 max(A) ở inference. Ghi riêng CLS và hybrid. Bản đồ A không rescale. Stop-gradient chặn ảnh hưởng trực tiếp của loss detection lên pixel, không đóng băng đầu vào detection qua các epoch.

## B-B | Kiểm tra tính dư thừa và trục text

Với đặc trưng hàng U_k sau convolution, đầu ra trước mixer là tổng U_k B_k F_kᵀ, F_k là khối 1024 cột của fusion. Thay B_k bằng B_k F_kᵀ, giữ mọi hệ số LoRA, cộng nhánh và bỏ fusion. [Mã gốc](https://github.com/upupmake/ACD-CLIP/blob/2685a6633d5466ff0255733d799ab9ce7b65a59a/model/adapter_modules.py) không có activation giữa hai phép tuyến tính này. Gộp tại snapshot chung E1 và đặt lại optimizer tương ứng cho cả hai arm đối chứng. Kiểm tra parity FP32 trên cùng input trước bước update. Mốc E1 cho B-B là trạng thái đã gộp. Hình học của Adam và khoảng cách tham số thay đổi sau gộp.

Với u = normalize(t_A − t_N) đã detach, dùng vector w_i khởi tạo 0, v = w_i − u(uᵀw_i). Trục mới normalize(u + v / sqrt(1 + ‖v‖²)) nhân lại ‖t_A − t_N‖. Chỉ phần hiệu chỉnh trực giao với u. Nếu norm hiệu gần 0, giữ margin gốc. Calibration, detection và anchor như B-A. Không dùng nhãn miền để chọn head. Ablate gộp riêng trước khi thêm vector.

## Đóng góp và phản biện

[ACD-CLIP](https://arxiv.org/abs/2508.07819) đã có Conv-LoRA và DFG. [AA-CLIP](https://openaccess.thecvf.com/content/CVPR2025/papers/Ma_AA-CLIP_Enhancing_Zero-Shot_Anomaly_Detection_via_Anomaly-Aware_CLIP_CVPR_2025_paper.pdf) nghiên cứu anchor ngữ nghĩa. [AF-CLIP](https://arxiv.org/abs/2507.19949) đã tối ưu cả classification và localization. Không nhận novelty từ phép gộp tuyến tính hay stop-gradient riêng lẻ. Câu hỏi có thể kiểm chứng là liệu neo **toán tử hiệu dụng** thay vì từng thừa số có giúp ổn định chuyển miền khi thay đổi cách tham số hóa hay không. Đối chứng bổ sung dùng penalty trên B_k F_kᵀ so với E1 rồi cap gradient từng family như trên. Penalty bất biến trước biến đổi giữ tích, gradient và optimizer không bất biến. Nếu không thắng neo tham số và baseline gộp đơn giản, bỏ claim. Chưa đủ bằng chứng về novelty Q1.

## Kế hoạch sau phê duyệt

Tạo split mới trước train, giữ riêng lớp VisA với lỗi thật, chia fold theo lớp và khóa manifest. Chọn thiết kế trên source, không nhìn Medical-6 để điều chỉnh. Chạy B-0 replay, anchor-only, detach + calibration-only, B-A, folded-only đối chứng E1, B-B không trục rồi có trục. So sánh gradient cosine, hiệu chuẩn CLS, pixel AP/PRO, drift của margin trên cùng source cache và seed ghép cặp. Bỏ biến thể không cải thiện trên source. Khóa cấu hình, 3 seed khi đủ ngân sách. Báo cáo đầy đủ E12/E20 và mọi dataset, mục tiêu Med-3 ≥78,11/79,75 và Med-6 AP >46,78. Medical-6 đã được khảo sát nên cần ngoại kiểm độc lập cho claim xác nhận.

Lệnh dự kiến, file runner chưa được triển khai. Sau phê duyệt phải qua smoke, parity, kiểm đếm tham số và preflight VRAM trước full. Một GPU, tuần tự các arm, BF16, TF32 off, batch 4. Ba thanh tqdm stderr cho arm, epoch/eval, batch với ETA, loss, it/s, VRAM, skips. stdout không ANSI, progress atomic và resume theo checkpoint, audit đủ 168 dòng mỗi seed/arm theo protocol hai decoder và hai chế độ đánh giá nếu có peer hợp lệ. B-0 không có peer thì chỉ báo core, 84 dòng, không nhân bản kết quả.

```bash
cd ~/ACD-CLIP-Workspace
tmux new-session -d -s pivot_b 'bash run_pivot_b.sh --smoke'
# Chỉ sau khi xem xét smoke và phê duyệt full
tmux new-session -d -s pivot_full 'bash run_pivot_b.sh --full'
```
