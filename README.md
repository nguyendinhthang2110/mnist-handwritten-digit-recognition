# Hệ thống Nhận dạng Chữ số Viết tay MNIST — 10 Phiên bản Mô hình & Ứng dụng Web Thực tế

Dự án bài tập lớn Khoa học Dữ liệu Ứng dụng xây dựng trọn vẹn quy trình từ **xử lý dữ liệu không rò rỉ**, **huấn luyện & đối sánh 10 phiên bản mô hình Học sâu (`A 1.0 → AF 1.0`)**, **thống kê phân tích lỗi**, đến **đóng gói ứng dụng web tương tác 3 tab (FastAPI + HTML/Tailwind/Chart.js)** bám sát các tiêu chí trong `Checklist_KHDLUD_v1.xlsx`.

---

## 1. Kết quả Thực nghiệm Nổi bật (Tập Test MNIST 10.000 Ảnh Độc lập)

- **Phân chia dữ liệu (Zero Data Leakage):** `50.000` Train / `10.000` Validation (chia Stratified `seed=42`) / `10.000` Test độc lập, chuẩn hóa pixel `[0, 1]`.
- **Mô hình xuất sắc nhất:** **`AF 1.0` — Lightweight Residual CNN** (Skip Connection + BatchNorm + Data Augmentation + Cosine Annealing):
  - **Test Accuracy:** **`99.55%`** (chỉ sai `45 / 10.000` mẫu — giảm **82%** số lỗi so với Baseline `A 1.0`)
  - **Macro F1-Score:** **`0.9955`**
  - **Thời gian suy luận TB:** **`0.3298 ms/ảnh`** (~3.030 ảnh/giây trên CPU thường)
  - **Dung lượng trọng số:** `681 KB` (`164.458` tham số)

| STT | Mã mô hình | Kiến trúc & Kỹ thuật nâng cấp | Số tham số | Val Acc (%) | Test Acc (%) | Macro F1 | Latency (ms/ảnh) |
| :-: | :--- | :--- | --: | --: | --: | --: | --: |
| 1 | **A 1.0** | MLP Baseline (1 lớp ẩn 128, `lr=0.001`, 10 ep) | 101.770 | 97.10 | 97.49 | 0.9748 | 0.0073 |
| 2 | **A 1.1** | Deep MLP (2 lớp ẩn 256-128, `lr=0.0005`, 15 ep) | 235.146 | 97.87 | 98.06 | 0.9805 | 0.0086 |
| 3 | **AB 1.0** | MLP + BatchNorm + Dropout(0.3) | 235.530 | 98.20 | 98.23 | 0.9822 | 0.0095 |
| 4 | **AC 1.0** | CNN cơ bản (Conv 32-64 + MaxPool + Dense 128) | 421.642 | 98.86 | 99.01 | 0.9900 | 0.1060 |
| 5 | **AC 1.1** | CNN cơ bản (`lr=0.0005`, 15 ep) | 421.642 | 98.88 | 99.04 | 0.9903 | 0.1001 |
| 6 | **ACD 1.0** | CNN + BatchNorm sau mỗi Conv + Dropout(0.25) | 421.866 | 99.17 | 99.22 | 0.9921 | 0.1260 |
| 7 | **ACD 1.1** | CNN + BN + Dropout + Data Augmentation (`±10°`, `10%`) | 421.866 | 99.31 | 99.31 | 0.9931 | 0.1649 |
| 8 | **AE 1.0** | Deep CNN 2 block kép + GlobalAveragePooling | 74.794 | 99.14 | 99.16 | 0.9915 | 0.3147 |
| 9 | **AE 1.1** | Deep CNN + Cosine Annealing + Label Smoothing (0.05) | 74.794 | 99.11 | 99.22 | 0.9921 | 0.2405 |
| 10 | **AF 1.0** | **Residual CNN nhẹ (Skip + BN + Augmentation)** | **164.458** | **99.50** | **99.55** | **0.9955** | **0.3298** |

---

## 2. Cấu trúc Thư mục Dự án

```text
BT nhận dạng số/
├── app.py                                       # Ứng dụng Web FastAPI (3 Tab tiếng Việt + Tiền xử lý ảnh thật)
├── templates/
│   └── index.html                               # Giao diện Web Tailwind CSS + Chart.js + Canvas vẽ tay
├── train_experiments.py                         # Script huấn luyện & đánh giá tuần tự 10 mô hình (A 1.0 -> AF 1.0)
├── models/
│   ├── best_mnist_model.pt                      # Trọng số mô hình tốt nhất (AF 1.0 - 99.55%)
│   └── baseline_a10_model.pt                    # Trọng số mô hình Baseline (A 1.0 - 97.44%) để so sánh trực tiếp
├── results/
│   ├── experiments.json                         # Lịch sử huấn luyện từng epoch & chỉ số 10 mô hình
│   ├── Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx        # Bảng Excel 5 cột chuẩn Checklist Bài tập lớn
│   ├── error_analysis.json                      # Thống kê lỗi chi tiết (45 lỗi, Top 10 cặp nhầm, per-digit F1)
│   ├── confusion_matrix.png                     # Biểu đồ Ma trận nhầm lẫn 10×10 trên tập Test
│   └── misclassified_samples.png                # Lưới 20 mẫu dự đoán sai điển hình trên tập Test
├── Checklist_KHDLUD_v1.xlsx                     # File Checklist gốc của học phần
├── BAO_CAO_TONG_HOP.md                          # Báo cáo tổng hợp chi tiết + Kịch bản quay video demo 5-10 phút
├── requirements.txt                             # Danh sách thư viện Python cần thiết
└── README.md                                    # Tài liệu hướng dẫn cài đặt & sử dụng
```

---

## 3. Hướng dẫn Cài đặt & Chạy Dự án

### Bước 1: Cài đặt thư viện
Yêu cầu Python 3.10+ (đã kiểm thử mượt trên Python 3.12):
```powershell
pip install -r requirements.txt
```

### Bước 2: Khởi chạy Ứng dụng Web Demo (Khuyến nghị chạy ngay)
Các file trọng số (`models/*.pt`) và kết quả thực nghiệm (`results/*`) đã được tạo sẵn, bạn có thể chạy ứng dụng web ngay lập tức:
```powershell
python app.py
```
Sau đó mở trình duyệt và truy cập: **http://127.0.0.1:8000**

**Tính năng trên 3 Tab giao diện:**
- **Tab 1 — Test nhận dạng chữ số thực tế:** Vẽ chữ số bằng chuột/cảm ứng, Upload ảnh chụp chữ số trên giấy trắng mực đen/xanh (tự động đảo nền, khử bóng, cắt bbox và căn giữa 28×28 chuẩn MNIST), rút ngẫu nhiên 1 mẫu từ Test MNIST và chuyển đổi qua lại giữa `AF 1.0` ↔ `A 1.0` để so sánh trực tiếp.
- **Tab 2 — Bảng so sánh mô hình (Checklist):** Bảng tương tác 5 cột đúng chuẩn Checklist, biểu đồ đường so sánh Accuracy & Latency qua 10 phiên bản và nút tải trực tiếp file Excel `Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx`.
- **Tab 3 — Thống kê & Phân tích lỗi:** Hiển thị Ma trận nhầm lẫn, Top 10 cặp chữ số dễ bị nhận nhầm nhất (`9 → 4`, `6 → 1`, `2 → 7`, ...) và lưới 20 mẫu dự đoán sai thực tế.

### Bước 3: Tái huấn luyện toàn bộ 10 mô hình (Tùy chọn)
Nếu muốn chạy lại toàn bộ chuỗi huấn luyện 10 mô hình từ đầu trên dữ liệu thật MNIST:
```powershell
python train_experiments.py
```

---

## 4. Tài liệu Ghép Báo cáo Cuối kỳ & Quay Video Demo
Xem toàn bộ bảng số liệu đầy đủ, phân tích nguyên nhân cải tiến mô hình, phân tích lỗi, quy trình ứng dụng nghiệp vụ (số hóa phiếu điểm / hóa đơn viết tay) và kịch bản quay video demo 5–10 phút tại file [BAO_CAO_TONG_HOP.md](BAO_CAO_TONG_HOP.md).
