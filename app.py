#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app.py
======
Ứng dụng Web Nhận dạng Chữ số Viết tay MNIST (FastAPI + HTML/Tailwind/Chart.js)
Gồm 3 tab tiếng Việt hoàn chỉnh:
  - Tab 1: Test nhận dạng chữ số thực tế (Canvas vẽ chuột/cảm ứng, Upload ảnh chụp giấy thật
           tự động tiền xử lý chuẩn MNIST 28x28, Lấy mẫu ngẫu nhiên từ Test MNIST, so sánh A 1.0 vs AF 1.0)
  - Tab 2: Bảng so sánh 10 phiên bản mô hình chuẩn Checklist 5 cột, biểu đồ đường Accuracy & Latency,
           nút tải trực tiếp file Excel Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx
  - Tab 3: Thống kê & Phân tích lỗi (Ma trận nhầm lẫn, Top cặp nhầm lẫn phổ biến, lưới mẫu dự đoán sai)

Khởi chạy:
    python app.py
"""

from __future__ import annotations

import base64
import io
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage
from torchvision import datasets

from train_experiments import MODEL_BUILDERS

# ============================================================================
# 1. ĐƯỜNG DẪN & KHỞI TẠO DỮ LIỆU / MÔ HÌNH
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
TEMPLATES_DIR = BASE_DIR / "templates"

BEST_MODEL_PATH = MODELS_DIR / "best_mnist_model.pt"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_a10_model.pt"
EXPERIMENTS_JSON_PATH = RESULTS_DIR / "experiments.json"
ERROR_ANALYSIS_JSON_PATH = RESULTS_DIR / "error_analysis.json"
CHECKLIST_XLSX_PATH = RESULTS_DIR / "Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(
    title="Nhận dạng Chữ số Viết tay MNIST",
    description="Ứng dụng web kiểm thử nhận dạng chữ số viết tay, đối sánh 10 mô hình & phân tích lỗi MNIST",
    version="1.0.0",
)

if RESULTS_DIR.exists():
    app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


class ModelRegistry:
    """Quản lý nạp các mô hình đã lưu (Mô hình tốt nhất AF 1.0 & Baseline A 1.0)."""

    def __init__(self) -> None:
        self.models: Dict[str, torch.nn.Module] = {}
        self.meta: Dict[str, Dict[str, Any]] = {}
        self.default_key: str = "best"
        self.test_images: Optional[np.ndarray] = None
        self.test_labels: Optional[np.ndarray] = None

    def load_all(self) -> None:
        # Nạp mô hình tốt nhất (AF 1.0)
        if BEST_MODEL_PATH.exists():
            ckpt = torch.load(str(BEST_MODEL_PATH), map_location=DEVICE, weights_only=False)
            m_name = ckpt["model_name"]
            model = MODEL_BUILDERS[m_name]().to(DEVICE)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            # Warm-up 1 lần để đo latency chính xác
            with torch.no_grad():
                _ = model(torch.zeros(1, 1, 28, 28, device=DEVICE))
            self.models["best"] = model
            self.meta["best"] = {
                "key": "best",
                "model_name": m_name,
                "label": f"{m_name} — {ckpt.get('short_title', 'Mô hình tốt nhất')} (★ Tốt nhất - {ckpt['test_metrics']['test_accuracy_percent']}%)",
                "test_accuracy_percent": ckpt["test_metrics"]["test_accuracy_percent"],
                "macro_f1": ckpt["test_metrics"]["macro_f1_score"],
                "is_best": True,
            }

        # Nạp mô hình Baseline A 1.0 (nếu có)
        if BASELINE_MODEL_PATH.exists():
            ckpt_b = torch.load(str(BASELINE_MODEL_PATH), map_location=DEVICE, weights_only=False)
            m_name_b = ckpt_b["model_name"]
            model_b = MODEL_BUILDERS[m_name_b]().to(DEVICE)
            model_b.load_state_dict(ckpt_b["model_state_dict"])
            model_b.eval()
            with torch.no_grad():
                _ = model_b(torch.zeros(1, 1, 28, 28, device=DEVICE))
            self.models["baseline"] = model_b
            self.meta["baseline"] = {
                "key": "baseline",
                "model_name": m_name_b,
                "label": f"{m_name_b} — {ckpt_b.get('short_title', 'MLP Baseline')} (Baseline - {ckpt_b['test_metrics']['test_accuracy_percent']}%)",
                "test_accuracy_percent": ckpt_b["test_metrics"]["test_accuracy_percent"],
                "macro_f1": ckpt_b["test_metrics"]["macro_f1_score"],
                "is_best": False,
            }

        if not self.models:
            raise RuntimeError("Không tìm thấy file trọng số trong thư mục models/. Hãy chạy train_experiments.py trước.")

        # Nạp tập Test MNIST để hỗ trợ nút 'Lấy ngẫu nhiên 1 mẫu từ tập Test MNIST'
        raw_test = datasets.MNIST(root=str(DATA_DIR), train=False, download=True)
        self.test_images = raw_test.data.numpy()  # uint8 (10000, 28, 28)
        self.test_labels = raw_test.targets.numpy()  # int64 (10000,)

    def predict(self, img_28x28_float: np.ndarray, model_key: str = "best") -> Dict[str, Any]:
        """Chạy suy luận trên ảnh 28x28 float32 [0, 1] và trả về xác suất 10 lớp + latency (ms)."""
        if model_key not in self.models:
            model_key = "best" if "best" in self.models else next(iter(self.models.keys()))
        model = self.models[model_key]
        tensor = torch.from_numpy(img_28x28_float).unsqueeze(0).unsqueeze(0).to(DEVICE, dtype=torch.float32)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(tensor)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_digit = int(np.argmax(probs))
        confidence_pct = float(probs[pred_digit] * 100.0)
        return {
            "model_key": model_key,
            "model_name": self.meta[model_key]["model_name"],
            "model_label": self.meta[model_key]["label"],
            "predicted_digit": pred_digit,
            "confidence_percent": round(confidence_pct, 2),
            "inference_time_ms": round(latency_ms, 3),
            "probabilities": [round(float(p * 100.0), 2) for p in probs],
        }


REGISTRY = ModelRegistry()


@app.on_event("startup")
def on_startup() -> None:
    REGISTRY.load_all()


# ============================================================================
# 2. TIỀN XỬ LÝ ẢNH CHỮ SỐ VIẾT TAY CHUẨN MNIST (28x28, NÉT TRẮNG NỀN ĐEN)
# ============================================================================
def _otsu_threshold(gray: np.ndarray) -> float:
    """Tính ngưỡng Otsu tối ưu trên mảng float [0, 255] mà không cần OpenCV."""
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    if total == 0:
        return 128.0
    sum_total = np.dot(np.arange(256, dtype=np.float64), hist)
    sum_bg = 0.0
    weight_bg = 0.0
    max_var = -1.0
    threshold = 128.0
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = float(t)
    return threshold


def preprocess_to_mnist(pil_img: Image.Image, source_mode: str = "upload") -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Chuyển ảnh bất kỳ (ảnh vẽ canvas hoặc ảnh chụp chữ số trên giấy trắng mực đen/xanh)
    về đúng chuẩn MNIST 28x28:
      1. Xử lý kênh Alpha (nếu PNG trong suốt -> đặt nền trắng cho upload, nền đen cho canvas).
      2. Chuyển sang ảnh xám (Grayscale).
      3. Tự động phát hiện nền sáng (ảnh chụp giấy trắng) qua viền ảnh -> đảo màu (Invert)
         thành nét trắng trên nền đen.
      4. Khử nền xám / bóng đổ giấy chụp thực tế bằng ngưỡng thích nghi nhẹ + chuẩn hóa tương phản.
      5. Cắt sát vùng chữ số theo bounding box (loại bỏ nhiễu rìa nhỏ).
      6. Scale giữ nguyên tỷ lệ khung hình vào hộp tối đa 20x20, đặt vào khung 28x28 và căn giữa
         theo trọng tâm khối lượng (Center of Mass) đúng theo chuẩn tạo tập dữ liệu MNIST gốc.
    """
    info: Dict[str, Any] = {
        "source_mode": source_mode,
        "original_size": [pil_img.width, pil_img.height],
        "inverted_background": False,
        "bbox": None,
        "is_empty": False,
    }

    # Bước 1: Chuẩn hóa EXIF orientation & kênh màu
    pil_img = ImageOps.exif_transpose(pil_img)
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        bg_color = (0, 0, 0, 255) if source_mode == "canvas" else (255, 255, 255, 255)
        bg = Image.new("RGBA", rgba.size, bg_color)
        pil_img = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        pil_img = pil_img.convert("RGB")

    # Bước 2: Chuyển ảnh xám
    gray_pil = ImageOps.grayscale(pil_img)
    arr = np.asarray(gray_pil, dtype=np.float32)

    # Bước 3: Kiểm tra màu nền thông qua các pixel viền (border median)
    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    border_median = float(np.median(border_pixels))
    mean_val = float(np.mean(arr))

    if source_mode != "canvas" and (border_median > 127.0 or mean_val > 140.0):
        arr = 255.0 - arr
        info["inverted_background"] = True
    elif source_mode == "canvas" and border_median > 180.0:
        arr = 255.0 - arr
        info["inverted_background"] = True

    # Bước 4: Làm sạch nền cho ảnh chụp thực tế (giấy có bóng sáng / nhiễu camera)
    if source_mode == "upload":
        # Trừ nền cục bộ ước lượng bằng Gaussian blur bán kính lớn để loại bỏ bóng đổ không đều
        radius = max(12, min(arr.shape) // 6)
        blur_bg = np.asarray(
            Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(radius=radius)
            ),
            dtype=np.float32,
        )
        # Chỉ trừ phần nền nếu ảnh có độ sáng nền cao (ảnh chụp giấy thật)
        bg_level = float(np.percentile(arr, 40))
        if bg_level > 15.0:
            arr = np.clip(arr - blur_bg * 0.85, 0.0, 255.0)

        # Dùng ngưỡng Otsu để dọn sạch nền xám, giữ trọn độ mượt của nét mực
        if arr.max() > 10.0:
            norm_255 = (arr / arr.max()) * 255.0
            otsu_t = _otsu_threshold(norm_255)
            # Đẩy các pixel dưới ngưỡng nền về 0, giữ nguyên cường độ nét chữ mượt mà
            clean_t = max(25.0, otsu_t * 0.65)
            arr = np.where(norm_255 >= clean_t, norm_255, 0.0)
            # Giãn tương phản phần nét chữ lên [0, 255]
            if arr.max() > 0:
                p98 = float(np.percentile(arr[arr > 0], 98)) if np.any(arr > 0) else float(arr.max())
                arr = np.clip(arr / max(p98, 1.0) * 255.0, 0.0, 255.0)
    else:
        # Với bảng vẽ canvas hoặc mẫu MNIST: cắt nhiễu rất nhỏ
        arr = np.where(arr > 12.0, arr, 0.0)

    # Kiểm tra ảnh trống
    if arr.max() < 15.0 or np.count_nonzero(arr > 20.0) < 4:
        info["is_empty"] = True
        return np.zeros((28, 28), dtype=np.float32), info

    # Bước 5: Tìm Bounding Box của chữ số (bỏ qua đốm nhiễu quá nhỏ)
    mask = arr > max(20.0, float(arr.max()) * 0.15)
    labeled, num_features = ndimage.label(mask)
    if num_features > 1:
        sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
        max_size = float(np.max(sizes))
        # Giữ lại tất cả thành phần có kích thước >= 8% thành phần lớn nhất (giữ dấu chấm/nét đứt của chữ số)
        keep_mask = np.zeros_like(mask)
        for comp_idx, sz in enumerate(sizes, start=1):
            if sz >= max(3.0, max_size * 0.08):
                keep_mask |= labeled == comp_idx
        if np.any(keep_mask):
            mask = keep_mask
            arr = np.where(mask, arr, 0.0)

    ys, xs = np.where(mask)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    info["bbox"] = [x_min, y_min, x_max, y_max]

    cropped = arr[y_min : y_max + 1, x_min : x_max + 1]
    h, w = cropped.shape

    # Nếu nét quá mảnh trên ảnh độ phân giải cao, làm dày nhẹ trước khi thu nhỏ xuống 20x20
    if source_mode == "upload" and max(h, w) > 80:
        dilate_iter = max(1, min(3, max(h, w) // 140))
        cropped = ndimage.grey_dilation(cropped, size=(2 * dilate_iter + 1, 2 * dilate_iter + 1))

    # Bước 6: Resize giữ nguyên tỷ lệ để cạnh dài nhất = 20px (chuẩn MNIST)
    scale = 20.0 / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized_pil = Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8)).resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )
    resized = np.asarray(resized_pil, dtype=np.float32)

    # Đặt vào chính giữa khung 28x28
    canvas_28 = np.zeros((28, 28), dtype=np.float32)
    pad_y = (28 - new_h) // 2
    pad_x = (28 - new_w) // 2
    canvas_28[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    # Căn chỉnh theo trọng tâm khối lượng (Center of Mass) về tâm (13.5, 13.5) giống MNIST chuẩn
    if canvas_28.sum() > 0:
        cy, cx = ndimage.center_of_mass(canvas_28)
        shift_y = np.clip(13.5 - cy, -4.0, 4.0)
        shift_x = np.clip(13.5 - cx, -4.0, 4.0)
        canvas_28 = ndimage.shift(canvas_28, shift=(shift_y, shift_x), order=1, mode="constant", cval=0.0)

    # Chuẩn hóa về [0.0, 1.0]
    max_val = float(canvas_28.max())
    if max_val > 0:
        canvas_28 = np.clip(canvas_28 / max_val, 0.0, 1.0)

    return canvas_28.astype(np.float32), info


def array_28x28_to_base64_png(img_float: np.ndarray, scale_size: int = 168) -> str:
    """Chuyển ảnh 28x28 [0, 1] thành data URL PNG (phóng to giữ pixel sắc nét để hiển thị kiểm tra)."""
    uint8_img = np.clip(img_float * 255.0, 0, 255).astype(np.uint8)
    pil = Image.fromarray(uint8_img, mode="L").resize((scale_size, scale_size), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# ============================================================================
# 3. CÁC API ENDPOINTS
# ============================================================================
@app.get("/", response_class=HTMLResponse)
def serve_home() -> HTMLResponse:
    html_path = TEMPLATES_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="Không tìm thấy templates/index.html")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/dashboard-data")
def get_dashboard_data() -> JSONResponse:
    """Trả về toàn bộ dữ liệu cho 3 tab: danh sách mô hình suy luận, kết quả 10 mô hình, bảng Checklist và phân tích lỗi."""
    if not EXPERIMENTS_JSON_PATH.exists() or not ERROR_ANALYSIS_JSON_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Thiếu file kết quả experiments.json hoặc error_analysis.json. Hãy chạy train_experiments.py trước.",
        )

    with open(EXPERIMENTS_JSON_PATH, "r", encoding="utf-8") as f:
        experiments_data = json.load(f)
    with open(ERROR_ANALYSIS_JSON_PATH, "r", encoding="utf-8") as f:
        error_data = json.load(f)

    # Đọc trực tiếp 5 cột từ file Excel Checklist để bảo đảm khớp 100% với file tải về
    checklist_rows: List[Dict[str, Any]] = []
    if CHECKLIST_XLSX_PATH.exists():
        df_xlsx = pd.read_excel(str(CHECKLIST_XLSX_PATH))
        for _, row in df_xlsx.iterrows():
            checklist_rows.append(
                {
                    "stt": int(row["STT"]),
                    "ten_mo_hinh": str(row["Tên mô hình"]),
                    "thong_so": str(row["Thông số (Siêu tham số)"]),
                    "ket_qua": str(row["Kết quả đánh giá theo các chỉ số"]),
                    "chu_giai": str(row["Chú giải"]),
                }
            )

    # Trích xuất thêm hình ảnh base64 cho 20 mẫu dự đoán sai (hiển thị tương tác mượt hơn)
    mis_samples_with_img = []
    if REGISTRY.test_images is not None:
        for item in error_data.get("typical_20_misclassified_samples", []):
            t_idx = int(item["test_index"])
            img_norm = REGISTRY.test_images[t_idx].astype(np.float32) / 255.0
            mis_samples_with_img.append(
                {
                    **item,
                    "image_base64": array_28x28_to_base64_png(img_norm, scale_size=112),
                }
            )

    available_models = list(REGISTRY.meta.values())
    return JSONResponse(
        {
            "available_models": available_models,
            "experiments_data": experiments_data,
            "checklist_rows": checklist_rows,
            "error_analysis": error_data,
            "misclassified_samples_interactive": mis_samples_with_img,
        }
    )


@app.post("/api/predict-canvas")
async def predict_canvas(payload: Dict[str, Any]) -> JSONResponse:
    """Nhận ảnh dataURL từ bảng vẽ Canvas, tiền xử lý chuẩn MNIST và dự đoán bằng mô hình đã chọn."""
    image_data = payload.get("image_data", "")
    model_key = payload.get("model_key", "best")
    if not image_data or "," not in image_data:
        raise HTTPException(status_code=400, detail="Dữ liệu ảnh từ bảng vẽ không hợp lệ.")

    try:
        raw_bytes = base64.b64decode(image_data.split(",", 1)[1])
        pil_img = Image.open(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không thể đọc ảnh canvas: {exc}")

    processed_28, proc_info = preprocess_to_mnist(pil_img, source_mode="canvas")
    if proc_info["is_empty"]:
        return JSONResponse(
            {"error": "Bảng vẽ đang trống! Vui lòng vẽ một chữ số từ 0 đến 9 trước khi nhận dạng."},
            status_code=400,
        )

    prediction = REGISTRY.predict(processed_28, model_key=model_key)
    return JSONResponse(
        {
            "prediction": prediction,
            "preprocessed_image": array_28x28_to_base64_png(processed_28, scale_size=168),
            "preprocess_info": proc_info,
        }
    )


@app.post("/api/predict-upload")
async def predict_upload(
    file: UploadFile = File(...),
    model_key: str = Form("best"),
) -> JSONResponse:
    """Nhận ảnh chụp chữ số viết tay từ thiết bị người dùng, tự động tiền xử lý chuẩn MNIST 28x28 và nhận dạng."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File ảnh tải lên bị trống.")

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"File tải lên không phải ảnh hợp lệ: {exc}")

    processed_28, proc_info = preprocess_to_mnist(pil_img, source_mode="upload")
    if proc_info["is_empty"]:
        return JSONResponse(
            {
                "error": "Không phát hiện được nét chữ số rõ ràng trong ảnh tải lên. "
                "Vui lòng chụp rõ nét chữ số trên nền tương phản tốt hơn."
            },
            status_code=400,
        )

    prediction = REGISTRY.predict(processed_28, model_key=model_key)
    return JSONResponse(
        {
            "prediction": prediction,
            "preprocessed_image": array_28x28_to_base64_png(processed_28, scale_size=168),
            "preprocess_info": proc_info,
        }
    )


@app.get("/api/random-test-sample")
def random_test_sample(model_key: str = "best") -> JSONResponse:
    """Lấy ngẫu nhiên 1 ảnh từ tập Test MNIST (10.000 ảnh) và dự đoán ngay bằng mô hình đang chọn."""
    if REGISTRY.test_images is None or REGISTRY.test_labels is None:
        raise HTTPException(status_code=500, detail="Chưa tải được tập Test MNIST.")

    idx = random.randint(0, len(REGISTRY.test_labels) - 1)
    img_float = REGISTRY.test_images[idx].astype(np.float32) / 255.0
    true_label = int(REGISTRY.test_labels[idx])

    prediction = REGISTRY.predict(img_float, model_key=model_key)
    return JSONResponse(
        {
            "test_index": idx,
            "true_label": true_label,
            "is_correct": prediction["predicted_digit"] == true_label,
            "prediction": prediction,
            "preprocessed_image": array_28x28_to_base64_png(img_float, scale_size=168),
            "raw_mnist_28x28_base64": array_28x28_to_base64_png(img_float, scale_size=280),
        }
    )


@app.post("/api/predict-preprocessed")
async def predict_preprocessed(payload: Dict[str, Any]) -> JSONResponse:
    """Cho phép chuyển đổi ngay dropdown mô hình (A 1.0 vs AF 1.0) trên cùng một ảnh 28x28 hiện có mà không cần vẽ/upload lại."""
    image_data = payload.get("preprocessed_image", "")
    model_key = payload.get("model_key", "best")
    if not image_data or "," not in image_data:
        raise HTTPException(status_code=400, detail="Không có ảnh đầu vào hiện tại để chạy lại.")

    raw_bytes = base64.b64decode(image_data.split(",", 1)[1])
    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L").resize((28, 28), Image.Resampling.NEAREST)
    img_float = np.asarray(pil_img, dtype=np.float32) / 255.0
    prediction = REGISTRY.predict(img_float, model_key=model_key)
    return JSONResponse({"prediction": prediction})


@app.get("/api/download-checklist")
def download_checklist() -> FileResponse:
    """Tải trực tiếp file Excel Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx."""
    if not CHECKLIST_XLSX_PATH.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx")
    return FileResponse(
        path=str(CHECKLIST_XLSX_PATH),
        filename="Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
