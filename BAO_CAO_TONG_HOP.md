# BÁO CÁO TỔNG HỢP BÀI TẬP LỚN
## ĐỀ TÀI: XÂY DỰNG HỆ THỐNG NHẬN DẠNG CHỮ SỐ VIẾT TAY SỬ DỤNG HỌC SÂU TRÊN BỘ DỮ LIỆU MNIST VÀ ĐÓNG GÓI ỨNG DỤNG WEB THỰC TẾ

> Tài liệu này được biên soạn bám sát 100% cấu trúc **20 hạng mục** trong [Checklist_KHDLUD_v1.xlsx](Checklist_KHDLUD_v1.xlsx) (Sheet `Nhóm 01 người`), điền sẵn toàn bộ số liệu thực nghiệm thật trích xuất trực tiếp từ [experiments.json](results/experiments.json), [error_analysis.json](results/error_analysis.json) và bảng [Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx](results/Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx).

---

## PHẦN 0: BẢNG ĐỐI CHIẾU HOÀN THÀNH THEO `Checklist_KHDLUD_v1.xlsx`

| STT | Nhóm yêu cầu | Hạng mục cụ thể trong Checklist | Trạng thái | Minh chứng trong dự án |
| :-: | :--- | :--- | :-: | :--- |
| 1 | **Xử lý dữ liệu (2đ)** | Thu thập dữ liệu từ nhiều nguồn | ✅ Đạt | Tích hợp nguồn chuẩn quốc tế **MNIST** (`torchvision.datasets.MNIST`, dự phòng `sklearn.datasets.fetch_openml('mnist_784')`) + mở rộng đầu vào **ảnh chụp thực tế ngoài đời** (giấy trắng mực đen/xanh) & **nét vẽ tay trực tiếp** qua Web App (`app.py`). |
| 2 | | Đánh nhãn dữ liệu | ✅ Đạt | 70.000 mẫu MNIST được gán nhãn kiểm định 10 lớp (`0–9`); người dùng kiểm thử thực tế có thể đối chiếu nhãn gốc khi rút ngẫu nhiên mẫu Test và kiểm tra ảnh 28×28 sau tiền xử lý. |
| 3 | | Tiền xử lý dữ liệu | ✅ Đạt | Chuẩn hóa pixel `[0, 255] → [0.0, 1.0]`, chia **Stratified** chống rò rỉ dữ liệu (`Zero Data Leakage`), Data Augmentation (`±10°`, dịch `10%`) chỉ áp dụng trên Train; pipeline xử lý ảnh chụp thực tế (khử bóng đổ, đảo nền sáng, Otsu threshold, cắt bbox, căn tâm trọng khối 28×28). |
| 4 | | Thống kê dữ liệu mẫu | ✅ Đạt | Bảng phân bố chi tiết 10 chữ số trên cả 3 tập Train (50.000), Validation (10.000), Test (10.000) trong Mục 1.3 & `results/experiments.json`. |
| 5 | **Đánh giá mô hình (1đ)** | Đề xuất và lựa chọn các tiêu chí đánh giá (độ chính xác, tốc độ, khả năng ứng dụng...) | ✅ Đạt | 4 nhóm tiêu chí rõ ràng: **Test Accuracy (%)**, **Macro F1-Score**, **Thời gian suy luận TB (ms/ảnh)**, và **Số tham số / Khả năng khái quát hóa ngoài đời**. |
| 6 | | Thống kê và phân tích lỗi | ✅ Đạt | Báo cáo [error_analysis.json](results/error_analysis.json), Ma trận nhầm lẫn [confusion_matrix.png](results/confusion_matrix.png), Lưới 20 mẫu sai điển hình [misclassified_samples.png](results/misclassified_samples.png) và Tab 3 trên Web App. |
| 7–16 | **Cải tiến mô hình (5đ)** | 10 phiên bản mô hình (`A 1.0` → `AF 1.0`) | ✅ Đạt | Huấn luyện & đánh giá đầy đủ 10/10 mô hình với full 10–15 epochs; xuất đủ [experiments.json](results/experiments.json) và bảng 5 cột [Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx](results/Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx). |
| 17 | **Đóng gói mô hình (2đ)** | Video demo chương trình (5–10 phút) | ✅ Sẵn sàng quay | Kịch bản quay chi tiết từng phút (0:00 → 8:30) đi kèm ở **Phần 5** của báo cáo này. |
| 18 | | Có khả năng ứng dụng vào một ngữ cảnh cụ thể (ở đâu, ai dùng) | ✅ Đạt | Trình bày chi tiết 3 ngữ cảnh thực tế (Số hóa phiếu điểm thi, Hóa đơn bán lẻ/phiếu kho viết tay, Phiếu khảo sát/bưu chính) ở **Phần 4.2**. |
| 19 | | Nêu cách ứng dụng mô hình vào bài toán nghiệp vụ | ✅ Đạt | Thiết kế kiến trúc quy trình nghiệp vụ 5 bước (Chụp/Scan → Cắt ô số → Tiền xử lý 28×28 → Suy luận `AF 1.0` → Cơ chế hậu kiểm Human-in-the-Loop theo ngưỡng độ tin cậy) ở **Phần 4.3**. |
| 20 | | Các chỉ số đánh giá mô hình đủ điều kiện ứng dụng thực tế | ✅ Đạt | Mô hình tốt nhất `AF 1.0` đạt **99.55% Test Accuracy**, **0.9955 Macro F1**, **0.3298 ms/ảnh** (≈ 3.030 ảnh/giây trên CPU thường), dung lượng trọng số chỉ **681 KB** — hoàn toàn đạt chuẩn triển khai sản xuất. |

---

## PHẦN 1: XỬ LÝ DỮ LIỆU (2 ĐIỂM)

### 1.1. Nguồn dữ liệu và Cấu trúc
- **Bộ dữ liệu chính (Benchmark chuẩn quốc tế):** **MNIST** (Modified National Institute of Standards and Technology) gồm **70.000 ảnh chữ số viết tay** từ `0` đến `9`, kích thước ảnh xám `28 × 28` pixel, mỗi điểm ảnh có cường độ sáng nguyên trong khoảng `[0, 255]`. Trong mã nguồn [train_experiments.py](train_experiments.py), dữ liệu được nạp từ `torchvision.datasets.MNIST` và có cơ chế dự phòng tự động từ `sklearn.datasets.fetch_openml('mnist_784')`.
- **Nguồn dữ liệu kiểm thử thực tế bổ sung (Real-world Input):** Ứng dụng web [app.py](app.py) hỗ trợ kiểm thử trực tiếp trên ảnh chụp chữ số viết tay ngoài đời (viết bằng bút bi mực đen/xanh trên giấy trắng có bóng ánh sáng) và nét vẽ trực tiếp từ chuột/màn hình cảm ứng.

### 1.2. Quy trình Tiền xử lý & Đảm bảo Chống Rò rỉ Dữ liệu (Zero Data Leakage)
1. **Chuẩn hóa miền giá trị pixel:** Mọi điểm ảnh `uint8 [0, 255]` được chuyển sang `float32` và chia cho `255.0` để đưa chính xác về đoạn `[0.0, 1.0]`, giúp gradient ổn định và hội tụ nhanh hơn với bộ tối ưu `Adam`.
2. **Phân chia tập Train / Validation / Test nghiêm ngặt (`seed = 42`):**
   - Giữ nguyên **10.000 ảnh Test** chuẩn quốc tế ở trạng thái **khóa hoàn toàn** trong suốt quá trình huấn luyện, tinh chỉnh siêu tham số và chọn checkpoint.
   - Sử dụng `StratifiedShuffleSplit(test_size=10000, random_state=42)` tách 60.000 ảnh gốc thành **50.000 ảnh Train** và **10.000 ảnh Validation** (kiểm chứng `assert` giao chỉ số bằng rỗng, bảo toàn tỷ lệ phân phối của cả 10 chữ số).
3. **Tăng cường dữ liệu (Data Augmentation) có kiểm soát:** Chỉ áp dụng biến đổi hình học nhẹ (`RandomAffine`: xoay ngẫu nhiên `±10°`, dịch ngang/dọc tối đa `10%`) **duy nhất trên tập Train** đối với hai phiên bản `ACD 1.1` và `AF 1.0` để mô phỏng độ nghiêng và độ lệch tâm của chữ viết tay thực tế; tập Validation và Test giữ nguyên ảnh gốc đã chuẩn hóa `[0, 1]`.
4. **Pipeline tiền xử lý ảnh chụp thực tế (`preprocess_to_mnist` trong `app.py`):**
   - Đọc ảnh & chuẩn hóa xoay EXIF $\rightarrow$ Chuyển ảnh xám (Grayscale).
   - Tự động nhận diện nền sáng thông qua trung vị viền ảnh $\rightarrow$ Đảo màu nền sáng thành nét trắng trên nền đen chuẩn MNIST.
   - Khử bóng đổ ánh sáng không đều bằng bộ lọc nền Gaussian Blur + phân ngưỡng **Otsu** kết hợp giãn tương phản.
   - Cắt sát vùng chữ số theo **Bounding Box** (lọc bỏ đốm nhiễu nhỏ < 8% kích thước nét chính).
   - Co giãn giữ nguyên tỷ lệ vào hộp `20 × 20` và đặt vào khung `28 × 28`, sau đó dịch chuyển **căn giữa theo trọng tâm khối lượng (Center of Mass)** về tọa độ `(13.5, 13.5)` giống hệt quy trình tạo tập MNIST gốc.

### 1.3. Thống kê Phân bố Dữ liệu Mẫu (70.000 ảnh)

| Chữ số | Tập Train (50.000) | Tập Validation (10.000) | Tập Test (10.000) | Tổng cộng (70.000) | Tỷ lệ (%) |
| :-: | --: | --: | --: | --: | --: |
| **0** | 4.936 | 987 | 980 | 6.903 | 9.86% |
| **1** | 5.618 | 1.124 | 1.135 | 7.877 | 11.25% |
| **2** | 4.965 | 993 | 1.032 | 6.990 | 9.99% |
| **3** | 5.109 | 1.022 | 1.010 | 7.141 | 10.20% |
| **4** | 4.868 | 974 | 982 | 6.824 | 9.75% |
| **5** | 4.518 | 903 | 892 | 6.313 | 9.02% |
| **6** | 4.932 | 986 | 958 | 6.876 | 9.82% |
| **7** | 5.221 | 1.044 | 1.028 | 7.293 | 10.42% |
| **8** | 4.876 | 975 | 974 | 6.825 | 9.75% |
| **9** | 4.957 | 992 | 1.009 | 6.958 | 9.94% |
| **Tổng** | **50.000** | **10.000** | **10.000** | **70.000** | **100.00%** |

*Nhận xét:* Dữ liệu cân bằng rất tốt giữa 10 lớp (dao động từ `9.02%` ở số `5` đến `11.25%` ở số `1`), phân bố giữa Train/Val/Test đồng nhất tuyệt đối nhờ chia Stratified.

---

## PHẦN 2: ĐÁNH GIÁ MÔ HÌNH & CẢI TIẾN 10 PHIÊN BẢN (6 ĐIỂM)

### 2.1. Tiêu chí Đánh giá Lựa chọn
Để đảm bảo đánh giá toàn diện cả khía cạnh học thuật lẫn triển khai thực tế, dự án sử dụng đồng thời **4 chỉ số**:
1. **Test Accuracy (%):** Tỷ lệ dự đoán đúng trên toàn bộ 10.000 ảnh Test độc lập.
2. **Macro F1-Score:** Trung bình không trọng số F1 của cả 10 chữ số `0–9`, đảm bảo mô hình không thiên vị lớp nhiều mẫu (như số `1`) mà bỏ sót lớp ít mẫu (như số `5`).
3. **Thời gian suy luận trung bình (`ms/ảnh`):** Đo bằng `time.perf_counter()` sau khi warm-up 5 batch, lấy trung vị qua 3 lượt chạy toàn bộ 10.000 ảnh Test trên CPU (`Intel Core i5-12400F`) để đánh giá tốc độ đáp ứng thời gian thực.
4. **Hiệu suất tham số & Khả năng khái quát hóa:** Số tham số khả huấn (`trainable_params`) và mức chênh lệch giữa `Train Accuracy` và `Validation/Test Accuracy`.

### 2.2. Bảng Tổng hợp So sánh 10 Phiên bản Mô hình (Đúng chuẩn Checklist)

> File Excel định dạng sẵn 5 cột: [results/Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx](results/Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx).

| STT | Tên mô hình | Thông số (Siêu tham số) | Số tham số | Val Acc (%) | Test Acc (%) | Macro F1 | Suy luận TB (ms/ảnh) | Chú giải tiến hóa |
| :-: | :--- | :--- | --: | --: | --: | --: | --: | :--- |
| 1 | **A 1.0** (MLP Baseline) | MLP 1 lớp ẩn (784→128→10), ReLU, Adam `lr=0.001`, batch 128, 10 epochs (Best ep 9) | 101.770 | 97.10 | **97.49** | 0.9748 | **0.0073** | Baseline tốc độ cực nhanh, làm mất cấu trúc không gian 2D. |
| 2 | **A 1.1** (Deep MLP) | MLP 2 lớp ẩn (784→256→128→10), ReLU, Adam `lr=0.0005`, 15 epochs (Best ep 13) | 235.146 | 97.87 | **98.06** | 0.9805 | 0.0086 | Tăng độ sâu & giảm `lr` giúp tăng **+0.57%** Test Acc so với A 1.0. |
| 3 | **AB 1.0** (MLP+BN+Drop) | MLP (256-128) + `BatchNorm1d` + `Dropout(0.3)`, Adam `lr=0.0005`, 15 epochs (Best ep 15) | 235.530 | 98.20 | **98.23** | 0.9822 | 0.0095 | Giảm mạnh overfitting (`Train 98.52%` vs `Val 98.20%`), tăng **+0.17%**. |
| 4 | **AC 1.0** (CNN Cơ bản) | 2 lớp Conv2D (32-64, 3×3) + MaxPool(2×2) + Dense 128, Adam `lr=0.001`, 10 epochs (Best ep 8) | 421.642 | 98.86 | **99.01** | 0.9900 | 0.1060 | Bước nhảy vọt **+0.78%** vượt mốc 99% nhờ trích xuất đặc trưng không gian 2D. |
| 5 | **AC 1.1** (CNN Tuned LR) | Kiến trúc AC 1.0, giảm `lr=0.0005`, tăng 15 epochs (Best ep 10) | 421.642 | 98.88 | **99.04** | 0.9903 | 0.1001 | Hội tụ ổn định hơn, `val_loss` giảm từ `0.0459 → 0.0415`. |
| 6 | **ACD 1.0** (CNN+BN+Drop) | Conv2D(32-64) + `BatchNorm2d` sau mỗi Conv + `Dropout(0.25)` + Dense 128, `lr=0.0005`, 15 ep (Best ep 12) | 421.866 | 99.17 | **99.22** | 0.9921 | 0.1260 | Chuẩn hóa kích hoạt & dropout giảm `val_loss` xuống `0.0308`, tăng **+0.18%**. |
| 7 | **ACD 1.1** (CNN+Aug) | Như ACD 1.0 + **Data Augmentation** (xoay `±10°`, dịch `10%`), `lr=0.0005`, 15 ep (Best ep 15) | 421.866 | 99.31 | **99.31** | 0.9931 | 0.1649 | Augmentation giảm lỗi trên nét chữ nghiêng/lệch tâm, tăng **+0.09%**. |
| 8 | **AE 1.0** (Deep CNN+GAP) | 2 Block kép `[Conv32-32→Pool]` → `[Conv64-64→Pool]` + `GlobalAvgPool` + Dense 128, `lr=0.001`, 15 ep (Best ep 14) | **74.794** | 99.14 | **99.16** | 0.9915 | 0.3147 | **Giảm 82% số tham số** (chỉ còn 74.8K) nhờ GAP nhưng vẫn giữ Acc > 99.15%. |
| 9 | **AE 1.1** (Deep CNN+Cos+LS) | Như AE 1.0 + `CosineAnnealingLR` + `Label Smoothing (0.05)`, 15 ep (Best ep 15) | **74.794** | 99.11 | **99.22** | 0.9921 | 0.2405 | Cosine LR + Label Smoothing cải thiện độ chính xác **+0.06%** và hiệu chuẩn xác suất. |
| 10 | **AF 1.0** (**Residual CNN**) | Stem 32 + 3 **Residual Blocks** `[32, 64, 64]` (Skip Connection + BN) + GAP + Dense 128 + **Augmentation** + Cosine LR, 15 ep (Best ep 14) | 164.458 | **99.50** | **99.55** | **0.9955** | 0.3298 | **★ MÔ HÌNH TỐT NHẤT:** Giảm **82% tổng số lỗi** so với Baseline (`251 → 45` lỗi). |

### 2.3. Phân tích Chuyên sâu Nguyên nhân Tăng Độ Chính xác qua Từng Giai đoạn
1. **Giai đoạn 1 — Cải tiến MLP (`A 1.0 → A 1.1 → AB 1.0`, từ `97.49%` lên `98.23%`):**
   - Tăng thêm một lớp ẩn (`256-128`) kết hợp giảm `lr=0.0005` giúp mạng biểu diễn được ranh giới phân loại phi tuyến phức tạp hơn (+0.57%).
   - Tuy nhiên `A 1.1` có dấu hiệu học thuộc dữ liệu huấn luyện (`Train Acc 99.73%` nhưng `Val Acc 97.87%`, lệch `1.86%`). Việc thêm `BatchNorm1d + Dropout(0.3)` ở `AB 1.0` đã kéo độ chênh Train–Val xuống chỉ còn `0.32%`, đẩy Test Accuracy lên `98.23%`.
2. **Giai đoạn 2 — Chuyển sang CNN & Regularization (`AC 1.0 → AC 1.1 → ACD 1.0 → ACD 1.1`, từ `99.01%` lên `99.31%`):**
   - Phép tích chập 2D (`Conv2D 3×3`) bảo toàn mối liên hệ không gian giữa các pixel lân cận (nét cong, góc nhọn, vòng khép kín), tạo bước nhảy lớn nhất trong toàn bộ chuỗi thí nghiệm (**+0.78%** từ `AB 1.0` lên `AC 1.0`).
   - Bổ sung `BatchNorm2d` sau mỗi lớp Conv + `Dropout(0.25)` (`ACD 1.0`) và đặc biệt là **Data Augmentation (`±10°`, dịch `10%`)** ở `ACD 1.1` ép mô hình học đặc trưng bất biến với độ nghiêng/lệch vị trí — giảm `val_loss` từ `0.0459` xuống chỉ còn `0.0233`.
3. **Giai đoạn 3 — Kiến trúc Sâu gọn nhẹ & Residual Learning (`AE 1.0 → AE 1.1 → AF 1.0`, đạt đỉnh `99.55%`):**
   - Thay `Flatten` (3.136 chiều) bằng `GlobalAveragePooling` (64 chiều) ở `AE 1.0` giúp cắt giảm tới **82% số tham số** (từ 421.8K xuống 74.8K) mà vẫn giữ độ chính xác `99.16%`; kết hợp `CosineAnnealingLR` và `Label Smoothing (0.05)` ở `AE 1.1` nâng tiếp lên `99.22%`.
   - Cuối cùng, kiến trúc **Residual CNN (`AF 1.0`)** tích hợp **nhánh tắt Skip Connection** giải quyết triệt để vấn đề suy giảm thông tin đặc trưng qua nhiều lớp tích chập, kết hợp đồng thời `BatchNorm + Data Augmentation + CosineAnnealingLR` giúp mô hình đạt đỉnh **99.55% Test Accuracy** (chỉ 164.458 tham số, nhẹ hơn 2.5 lần so với CNN truyền thống `ACD 1.1` nhưng chính xác hơn rõ rệt).

---

## PHẦN 3: THỐNG KÊ VÀ PHÂN TÍCH LỖI TRÊN TẬP TEST (`AF 1.0`)

### 3.1. Hiệu năng Chi tiết theo Từng Chữ số (`0–9`)

| Chữ số | Số mẫu Test | Dự đoán đúng | Số mẫu sai | Độ chính xác (%) | Precision | Recall | F1-Score |
| :-: | --: | --: | --: | --: | --: | --: | --: |
| **0** | 980 | 976 | 4 | 99.59% | 0.9969 | 0.9959 | 0.9964 |
| **1** | 1.135 | 1.132 | 3 | 99.74% | 0.9939 | 0.9974 | 0.9956 |
| **2** | 1.032 | 1.025 | 7 | 99.32% | 0.9961 | 0.9932 | 0.9947 |
| **3** | 1.010 | 1.008 | 2 | 99.80% | 0.9941 | 0.9980 | 0.9960 |
| **4** | 982 | 981 | 1 | **99.90%** | 0.9909 | 0.9990 | 0.9949 |
| **5** | 892 | 888 | 4 | 99.55% | 0.9955 | 0.9955 | 0.9955 |
| **6** | 958 | 949 | 9 | 99.06% | 0.9969 | 0.9906 | 0.9937 |
| **7** | 1.028 | 1.024 | 4 | 99.61% | 0.9932 | 0.9961 | 0.9947 |
| **8** | 974 | 972 | 2 | 99.80% | 0.9990 | 0.9980 | **0.9985** |
| **9** | 1.009 | 1.000 | 9 | 99.11% | 0.9990 | 0.9911 | 0.9950 |
| **Tổng / TB** | **10.000** | **9.955** | **45** | **99.55%** | **0.9956** | **0.9955** | **0.9955** |

### 3.2. Phân tích Top Cặp Chữ số Nhầm lẫn & Nguyên nhân Thực tế
Trên tổng số **45 mẫu dự đoán sai** (tỷ lệ lỗi chỉ **0.45%**), các lỗi tập trung vào các cặp có hình thái viết tay gần trùng nhau ngay cả với mắt người:
1. **`9 → 4` (7 ca — chiếm 15.56% tổng lỗi):** Người viết không khép kín phần vòng tròn phía trên của số `9` (ví dụ mẫu `#1901`, `#1232`, `#359`), khiến cấu trúc nét hở giống hệt chữ số `4`.
2. **`6 → 1` (5 ca — chiếm 11.11% tổng lỗi):** Chữ số `6` viết quá hẹp, nét vòng đáy bị dẹt hoặc đứt nét (như mẫu `#9698`, `#9679`), trông giống một nét sổ nghiêng của số `1`.
3. **`2 → 7` (4 ca — chiếm 8.89% tổng lỗi):** Chữ số `2` mất hoặc rất mờ nét ngang chân đế (như mẫu `#659`), làm mô hình nhận diện phần đầu cong + nét xiên giống số `7`.
4. **`2 → 3` (2 ca), `5 → 3` (2 ca), `6 → 0` (2 ca), `7 → 1` (2 ca), `7 → 2` (2 ca):** Do nét chữ viết ẩu, quá dày hoặc dính vòng (như mẫu `#2597` số `5` có nét cong hở giống `3`, mẫu `#445` số `6` có nét trên cụt giống `0`).

### 3.3. Phân tích Độ Tự tin (Confidence Calibration)
- **Độ tự tin trung bình trên 9.955 mẫu dự đoán ĐÚNG:** **`99.68%`**.
- **Độ tự tin trung bình trên 45 mẫu dự đoán SAI:** **`73.37%`** (trung vị `73.50%`), chỉ có `18/10.000` mẫu (`0.18%`) đoán sai ở mức tự tin `≥ 80%`.
- **Ý nghĩa nghiệp vụ:** Sự tách biệt cực rõ giữa phân phối độ tự tin đúng (`99.68%`) và sai (`73.37%`) cho phép thiết lập **ngưỡng cảnh báo hậu kiểm (`confidence < 85%`)** khi triển khai thực tế — tự động đẩy các chữ số mờ/viết ẩu cho nhân viên xác nhận lại, đẩy độ chính xác vận hành thực tế tiệm cận **99.9%+**.

*(Biểu đồ trực quan đi kèm để chèn trực tiếp vào Word/Slide báo cáo: `results/confusion_matrix.png` và `results/misclassified_samples.png`.)*

---

## PHẦN 4: ĐÓNG GÓI MÔ HÌNH & ỨNG DỤNG THỰC TẾ (2 ĐIỂM)

### 4.1. Đóng gói Phần mềm & Kiến trúc Ứng dụng Web (`app.py`)
- Trọng số mô hình tốt nhất `AF 1.0` được đóng gói gọn nhẹ trong `models/best_mnist_model.pt` (**681 KB**) cùng bản Baseline `A 1.0` (`models/baseline_a10_model.pt`) để đối chiếu trực tiếp.
- Xây dựng ứng dụng web hoàn chỉnh bằng **FastAPI + HTML/Tailwind CSS + Chart.js**, chia làm **3 Tab trực quan bằng tiếng Việt**:
  - **Tab 1 — Test nhận dạng chữ số thực tế:** Vẽ trực tiếp bằng chuột/cảm ứng, Upload ảnh chụp chữ số viết tay trên giấy thật (hiển thị ảnh 28×28 sau tiền xử lý để kiểm chứng), nút rút ngẫu nhiên mẫu Test MNIST, biểu đồ xác suất 10 lớp, độ tin cậy (%), thời gian suy luận (ms), và dropdown chuyển đổi so sánh trực tiếp `A 1.0` vs `AF 1.0`.
  - **Tab 2 — Bảng so sánh mô hình (Checklist):** Bảng tương tác 5 cột đúng chuẩn Checklist, ô tìm kiếm lọc mô hình, 2 biểu đồ đường Accuracy & Latency, và nút tải trực tiếp file Excel `Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx`.
  - **Tab 3 — Thống kê & Phân tích lỗi:** Thẻ KPI tổng quan, Ma trận nhầm lẫn, bảng xếp hạng Top 10 cặp chữ số dễ nhầm và lưới 20 mẫu dự đoán sai thực tế.

### 4.2. Ngữ cảnh Ứng dụng Thực tế (Địa chỉ & Đối tượng Sử dụng)
1. **Số hóa Phiếu chấm điểm thi & Bảng điểm viết tay tại Trường Đại học / Trung tâm Khảo thí:**
   - *Người sử dụng:* Cán bộ phòng Khảo thí, giảng viên chấm thi tự luận.
   - *Bài toán:* Hàng nghìn bài thi có ô ghi điểm số viết tay ở trang bìa cần nhập liệu vào hệ thống quản lý đào tạo.
2. **Số hóa Hóa đơn bán lẻ, Phiếu xuất/nhập kho viết tay tại Cửa hàng & Doanh nghiệp vừa và nhỏ (SME):**
   - *Người sử dụng:* Kế toán kho, nhân viên thu ngân / nhập liệu chứng từ.
   - *Bài toán:* Trích xuất nhanh số lượng hàng hóa, mã hàng, đơn giá từ các liên hóa đơn giấy viết tay hằng ngày.
3. **Phân loại Mã bưu chính (ZIP Code) / Phiếu khảo sát ý kiến khách hàng:**
   - *Người sử dụng:* Nhân viên vận hành bưu cục hoặc bộ phận chăm sóc khách hàng.

### 4.3. Quy trình Tích hợp Mô hình vào Bài toán Nghiệp vụ (Human-in-the-Loop)
```text
[1. Chụp/Scan chứng từ giấy]
        │
        ▼
[2. Cắt từng ô chữ số (ROI Segmentation) theo khung mẫu biểu]
        │
        ▼
[3. Tiền xử lý chuẩn MNIST (preprocess_to_mnist): Khử bóng -> Đảo nền -> Otsu -> Cắt bbox -> Căn tâm 28×28]
        │
        ▼
[4. Suy luận bằng Residual CNN (AF 1.0): Trả về Chữ số (0–9) + Độ tin cậy Softmax (%)]
        │
        ├─── Nếu Độ tin cậy >= 85% ──► [5a. Tự động ghi nhận vào CSDL / File Excel (xử lý >99% khối lượng)]
        │
        └─── Nếu Độ tin cậy < 85%  ──► [5b. Đánh dấu vàng đẩy sang màn hình Hậu kiểm (Nhân viên duyệt 1 click)]
```
*Đánh giá điều kiện triển khai thực tế:* Với **Test Accuracy 99.55%**, **Macro F1 = 0.9955**, thời gian suy luận chỉ **0.33 ms/chữ số trên CPU phổ thông** (xử lý ~3.000 chữ số/giây, không cần GPU đắt tiền) và dung lượng file trọng số chỉ **681 KB**, mô hình hoàn toàn đủ điều kiện triển khai thực tế tại các phòng khảo thí hoặc doanh nghiệp SME.

---

## PHẦN 5: KỊCH BẢN QUAY VIDEO DEMO CHƯƠNG TRÌNH (5 – 10 PHÚT)

| Mốc thời gian | Phân đoạn | Nội dung trình bày & Thao tác trên màn hình |
| :---: | :--- | :--- |
| **0:00 – 0:45** | **1. Giới thiệu đề tài & Bài toán** | Giới thiệu tên sinh viên, đề tài *Nhận dạng chữ số viết tay MNIST*, mục tiêu bám sát 4 nhóm tiêu chí trong `Checklist_KHDLUD_v1.xlsx` và bối cảnh ứng dụng thực tế (số hóa phiếu điểm / hóa đơn viết tay). |
| **0:45 – 1:45** | **2. Dữ liệu & Chống rò rỉ** | Mở nhanh `train_experiments.py` giải thích cách tải MNIST (70.000 ảnh), chuẩn hóa `[0, 1]`, chia Stratified **50.000 Train / 10.000 Val / 10.000 Test** (không đụng Test khi chọn mô hình) và Data Augmentation nhẹ (`±10°`, dịch `10%`). |
| **1:45 – 3:30** | **3. Demo Tab 2 — Đối sánh 10 mô hình** | Chạy `python app.py`, mở trình duyệt `http://127.0.0.1:8000`, bấm **Tab 2**. Chỉ vào biểu đồ đường Accuracy tăng dần từ `A 1.0 (97.49%)` → `AB 1.0 (98.23%)` → `AC 1.0 (99.01%)` → `ACD 1.1 (99.31%)` → đỉnh `AF 1.0 (99.55%)`. Giải thích sự đánh đổi giữa độ chính xác và tốc độ suy luận, sau đó bấm nút **Tải Excel Checklist** mở nhanh file `Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx` cho giảng viên thấy đúng 5 cột. |
| **3:30 – 5:00** | **4. Demo Tab 3 — Thống kê & Phân tích lỗi** | Chuyển sang **Tab 3**. Trình bày KPI `AF 1.0` chỉ sai `45/10.000` ảnh (`0.45%`), chỉ vào Ma trận nhầm lẫn ngoài đường chéo và Top cặp hay nhầm (`9 → 4`: 7 ca, `6 → 1`: 5 ca, `2 → 7`: 4 ca). Cuộn xuống lưới 20 mẫu dự đoán sai thực tế giải thích tại sao ngay cả mắt người cũng dễ nhầm các mẫu đó. |
| **5:00 – 7:30** | **5. Demo Tab 1 — Kiểm thử trực tiếp & Ảnh chụp thật** | Chuyển sang **Tab 1**: (1) Bấm **Lấy ngẫu nhiên 1 mẫu Test MNIST** 2–3 lần để thấy tốc độ suy luận ~1–2 ms; (2) Bấm **Xóa bảng vẽ**, tự vẽ tay vài chữ số (ví dụ số `8`, số `4`, số `9` viết hơi nghiêng) và bấm **Nhận dạng ngay**; (3) Đổi dropdown từ **AF 1.0** sang **A 1.0 (Baseline)** trên cùng nét vẽ khó để minh họa sự vượt trội của Residual CNN; (4) **Upload 1 ảnh chụp chữ số viết bằng bút trên giấy trắng** — chỉ rõ khung *Ảnh sau tiền xử lý 28×28* đã tự động đảo nền sáng, cắt sát chữ số và nhận dạng chính xác. |
| **7:30 – 8:30** | **6. Kết luận & Hướng phát triển** | Tổng kết quy trình ứng dụng nghiệp vụ với cơ chế hậu kiểm theo ngưỡng tin cậy `85%`, đề xuất hướng mở rộng nhận dạng chuỗi nhiều chữ số (CRNN / Detection + Classification) cho toàn bộ tờ phiếu điểm/hóa đơn. |
