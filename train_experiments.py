#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_experiments.py
====================
Dự án Nhận dạng Chữ số Viết tay trên Bộ dữ liệu Thực tế MNIST
- Chuẩn hóa pixel về [0, 1]
- Phân chia chặt chẽ Train (50.000) / Validation (10.000) / Test (10.000) chống rò rỉ dữ liệu
- Huấn luyện và đánh giá 10 phiên bản mô hình (A 1.0 -> AF 1.0) theo đúng quy ước Checklist BTL
- Xuất trọng số tốt nhất: models/best_mnist_model.pt
- Xuất toàn bộ lịch sử thực nghiệm: results/experiments.json
- Xuất bảng tổng hợp Excel 5 cột: results/Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx
- Xuất báo cáo & biểu đồ phân tích lỗi trên tập Test:
    + results/error_analysis.json
    + results/confusion_matrix.png
    + results/misclassified_samples.png
"""

from __future__ import annotations

import copy
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode


# ============================================================================
# 1. CẤU HÌNH CỐ ĐỊNH & TIỆN ÍCH TÁI LẬP KẾT QUẢ
# ============================================================================
SEED = 42
BATCH_SIZE = 128
NUM_CLASSES = 10

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


def set_seed(seed: int = SEED) -> None:
    """Cố định toàn bộ random seed để đảm bảo tính tái lập 100%."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# 2. TẢI DỮ LIỆU MNIST THỰC TẾ, CHUẨN HÓA [0, 1] & CHIA TẬP CHỐNG RÒ RỈ
# ============================================================================
class MNISTSubsetDataset(Dataset):
    """
    Dataset bọc mảng ảnh uint8 (N, 28, 28) và nhãn int64 (N,).
    - Chuẩn hóa pixel chính xác về miền [0.0, 1.0] bằng phép chia cho 255.0.
    - Chỉ áp dụng Data Augmentation trên tập Train khi mô hình yêu cầu.
    - Tuyệt đối không có rò rỉ thống kê hay mẫu dữ liệu giữa Train / Val / Test.
    """

    def __init__(
        self,
        images_uint8: np.ndarray,
        labels: np.ndarray,
        augment_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        assert images_uint8.ndim == 3 and images_uint8.shape[1:] == (28, 28)
        assert len(images_uint8) == len(labels)
        # Chuyển sẵn sang float32 trong đoạn [0.0, 1.0], shape (N, 1, 28, 28)
        self.images = torch.from_numpy(images_uint8).unsqueeze(1).to(torch.float32).div_(255.0)
        self.labels = torch.from_numpy(labels).to(torch.long)
        self.augment_transform = augment_transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        if self.augment_transform is not None:
            img = self.augment_transform(img)
            img = torch.clamp(img, 0.0, 1.0)
        return img, self.labels[idx]


def load_and_split_mnist(data_dir: Path, seed: int = SEED) -> Dict[str, Any]:
    """
    Tải tập MNIST gốc (60.000 Train gốc + 10.000 Test độc lập).
    Sử dụng StratifiedShuffleSplit để tách 60.000 ảnh gốc thành:
      - Train: 50.000 ảnh (cân bằng phân phối 10 chữ số)
      - Validation: 10.000 ảnh (cân bằng phân phối 10 chữ số)
      - Test: 10.000 ảnh chuẩn quốc tế (khóa hoàn toàn trong lúc train)
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    print("[1/5] Đang tải và kiểm tra bộ dữ liệu thực tế MNIST...")

    try:
        raw_train = datasets.MNIST(root=str(data_dir), train=True, download=True)
        raw_test = datasets.MNIST(root=str(data_dir), train=False, download=True)
        full_train_x = raw_train.data.numpy()  # uint8, (60000, 28, 28)
        full_train_y = raw_train.targets.numpy()  # int64, (60000,)
        test_x = raw_test.data.numpy()  # uint8, (10000, 28, 28)
        test_y = raw_test.targets.numpy()  # int64, (10000,)
        source_name = "torchvision.datasets.MNIST (tương đương keras.datasets.mnist / mnist_784)"
    except Exception as exc:
        print(f"  [!] Không tải được qua torchvision ({exc}), chuyển sang fetch_openml('mnist_784')...")
        from sklearn.datasets import fetch_openml

        mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        all_x = mnist.data.astype(np.uint8).reshape(-1, 28, 28)
        all_y = mnist.target.astype(np.int64)
        full_train_x, full_train_y = all_x[:60000], all_y[:60000]
        test_x, test_y = all_x[60000:], all_y[60000:]
        source_name = "sklearn.datasets.fetch_openml('mnist_784')"

    # Chia Stratified 50.000 Train / 10.000 Validation từ 60.000 mẫu gốc
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=10000, random_state=seed)
    train_idx, val_idx = next(splitter.split(full_train_x, full_train_y))

    # Kiểm tra nghiêm ngặt chống rò rỉ chỉ số (Zero Index Overlap)
    assert len(set(train_idx).intersection(set(val_idx))) == 0, "Phát hiện rò rỉ dữ liệu giữa Train và Val!"

    train_x, train_y = full_train_x[train_idx], full_train_y[train_idx]
    val_x, val_y = full_train_x[val_idx], full_train_y[val_idx]

    # Kiểm tra miền giá trị sau chuẩn hóa [0, 1]
    sample_norm = train_x[:100].astype(np.float32) / 255.0
    assert sample_norm.min() >= 0.0 and sample_norm.max() <= 1.0, "Pixel nằm ngoài đoạn [0, 1]!"

    def class_dist(y: np.ndarray) -> Dict[str, int]:
        vals, counts = np.unique(y, return_counts=True)
        return {str(int(k)): int(v) for k, v in zip(vals, counts)}

    split_info = {
        "source": source_name,
        "image_shape": [1, 28, 28],
        "pixel_range": [0.0, 1.0],
        "split_method": f"StratifiedShuffleSplit (seed={seed}) trên 60.000 ảnh gốc; giữ nguyên 10.000 ảnh Test độc lập",
        "zero_data_leakage_verified": True,
        "train_size": int(len(train_y)),
        "val_size": int(len(val_y)),
        "test_size": int(len(test_y)),
        "class_distribution": {
            "train": class_dist(train_y),
            "val": class_dist(val_y),
            "test": class_dist(test_y),
        },
    }

    print(
        f"  -> Hoàn tất tải & chuẩn hóa [0, 1]: "
        f"Train={len(train_y):,} | Val={len(val_y):,} | Test={len(test_y):,} (Zero Data Leakage)"
    )

    return {
        "train": (train_x, train_y),
        "val": (val_x, val_y),
        "test": (test_x, test_y),
        "meta": split_info,
    }


def get_light_augmentation() -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Data Augmentation nhẹ cho chữ viết tay thực tế ngoài đời:
    Xoay ngẫu nhiên ±10 độ và dịch chuyển ngang/dọc tối đa 10% (2.8 pixel).
    """
    return transforms.RandomAffine(
        degrees=10.0,
        translate=(0.10, 0.10),
        interpolation=InterpolationMode.BILINEAR,
        fill=0.0,
    )


# ============================================================================
# 3. ĐỊNH NGHĨA 10 KIẾN TRÚC MÔ HÌNH (A 1.0 -> AF 1.0)
# ============================================================================
class MLP_A10(nn.Module):
    """A 1.0: MLP Baseline (1 lớp ẩn 128 nơ-ron, ReLU)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLP_A11(nn.Module):
    """A 1.1: MLP tăng độ sâu (2 lớp ẩn 256-128, ReLU)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLP_AB10(nn.Module):
    """AB 1.0: MLP 2 lớp ẩn (256-128) bổ sung BatchNormalization và Dropout(0.3)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN_Basic(nn.Module):
    """AC 1.0 & AC 1.1: CNN cơ bản (2 lớp Conv2D 32-64 filter 3x3 + MaxPooling + Dense 128)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28x28 -> 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 14x14 -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class CNN_BN_Dropout(nn.Module):
    """ACD 1.0 & ACD 1.1: CNN thêm BatchNormalization sau mỗi lớp Conv2D và Dropout(0.25)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 14x14
            nn.Dropout2d(p=0.25),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 7x7
            nn.Dropout2d(p=0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class DeepCNN_DoubleBlock_GAP(nn.Module):
    """
    AE 1.0 & AE 1.1: Deep CNN 2 block kép
    (Conv 32-32 -> Pool -> Conv 64-64 -> Pool -> GlobalAveragePooling -> Dense 128).
    """

    def __init__(self) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28 -> 14
            nn.Dropout2d(p=0.15),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 14 -> 7
            nn.Dropout2d(p=0.15),
        )
        # Thêm 1 lớp Conv 3x3 mở rộng trường nhìn trên feature map 7x7 trước khi GAP
        # hoặc GAP trực tiếp trên 64 kênh theo đúng đặc tả kiến trúc:
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.gap(x)
        return self.classifier(x)


class ResidualBlock(nn.Module):
    """Khối Residual 2 lớp Conv 3x3 kèm BatchNorm và nhánh Skip Connection."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + identity, inplace=True)
        return out


class ResidualCNN_AF10(nn.Module):
    """
    AF 1.0: Kiến trúc Residual CNN nhẹ (tích hợp Skip Connection + BatchNorm + Data Augmentation).
    Stem(32) -> ResBlock(32->32) -> ResBlock(32->64, stride=2) -> ResBlock(64->64, stride=2)
    -> GlobalAvgPool -> Dense 128 -> Dense 10.
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResidualBlock(32, 32, stride=1)  # 28x28
        self.layer2 = ResidualBlock(32, 64, stride=2)  # 14x14
        self.layer3 = ResidualBlock(64, 64, stride=2)  # 7x7
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.15),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.gap(x)
        return self.classifier(x)


MODEL_BUILDERS: Dict[str, Callable[[], nn.Module]] = {
    "A 1.0": MLP_A10,
    "A 1.1": MLP_A11,
    "AB 1.0": MLP_AB10,
    "AC 1.0": CNN_Basic,
    "AC 1.1": CNN_Basic,
    "ACD 1.0": CNN_BN_Dropout,
    "ACD 1.1": CNN_BN_Dropout,
    "AE 1.0": DeepCNN_DoubleBlock_GAP,
    "AE 1.1": DeepCNN_DoubleBlock_GAP,
    "AF 1.0": ResidualCNN_AF10,
}


# ============================================================================
# 4. ĐẶC TẢ CHI TIẾT 10 THÍ NGHIỆM THEO ĐÚNG QUY ƯỚC CHECKLIST
# ============================================================================
@dataclass
class ExperimentSpec:
    stt: int
    name: str
    short_title: str
    lr: float
    epochs: int
    use_augmentation: bool
    use_cosine_scheduler: bool
    label_smoothing: float
    hyperparams_text: str
    base_note: str


EXPERIMENT_SPECS: List[ExperimentSpec] = [
    ExperimentSpec(
        stt=1,
        name="A 1.0",
        short_title="MLP Baseline",
        lr=0.001,
        epochs=10,
        use_augmentation=False,
        use_cosine_scheduler=False,
        label_smoothing=0.0,
        hyperparams_text=(
            "Kiến trúc: MLP 1 lớp ẩn (784 -> 128 -> 10), kích hoạt ReLU | "
            "Optimizer: Adam (lr=0.001) | Batch size: 128 | Epochs: 10 | Không chuẩn hóa/Dropout"
        ),
        base_note=(
            "Mô hình cơ sở (Baseline): mạng nơ-ron truyền thẳng phẳng hóa ảnh 28x28 thành vector 784 chiều; "
            "tốc độ suy luận cực nhanh nhưng làm mất cấu trúc không gian 2D của nét chữ."
        ),
    ),
    ExperimentSpec(
        stt=2,
        name="A 1.1",
        short_title="Deep MLP (256-128, Tuned LR)",
        lr=0.0005,
        epochs=15,
        use_augmentation=False,
        use_cosine_scheduler=False,
        label_smoothing=0.0,
        hyperparams_text=(
            "Kiến trúc: MLP 2 lớp ẩn (784 -> 256 -> 128 -> 10), ReLU | "
            "Optimizer: Adam (lr=0.0005) | Batch size: 128 | Epochs: 15"
        ),
        base_note=(
            "Tăng độ sâu lên 2 lớp ẩn (256-128) kết hợp giảm learning rate xuống 0.0005 và kéo dài 15 epochs "
            "giúp biểu diễn phi tuyến tốt hơn, hội tụ mượt hơn so với A 1.0."
        ),
    ),
    ExperimentSpec(
        stt=3,
        name="AB 1.0",
        short_title="MLP + BatchNorm + Dropout(0.3)",
        lr=0.0005,
        epochs=15,
        use_augmentation=False,
        use_cosine_scheduler=False,
        label_smoothing=0.0,
        hyperparams_text=(
            "Kiến trúc: MLP 2 lớp ẩn (256-128) + BatchNorm1d + Dropout(0.3) | "
            "Optimizer: Adam (lr=0.0005) | Batch size: 128 | Epochs: 15"
        ),
        base_note=(
            "Bổ sung BatchNormalization ổn định phân phối kích hoạt và Dropout(0.3) giảm đồng thích nghi nơ-ron, "
            "thu hẹp khoảng cách Train-Val (chống overfitting hiệu quả cho MLP)."
        ),
    ),
    ExperimentSpec(
        stt=4,
        name="AC 1.0",
        short_title="CNN Cơ bản (Conv 32-64)",
        lr=0.001,
        epochs=10,
        use_augmentation=False,
        use_cosine_scheduler=False,
        label_smoothing=0.0,
        hyperparams_text=(
            "Kiến trúc: Conv2D(32, 3x3)+MaxPool(2x2) -> Conv2D(64, 3x3)+MaxPool(2x2) -> Dense(128) -> 10, ReLU | "
            "Optimizer: Adam (lr=0.001) | Batch size: 128 | Epochs: 10"
        ),
        base_note=(
            "Bước nhảy vọt sang CNN: khai thác đặc trưng cục bộ 2D (cạnh, nét cong, giao điểm) và bất biến dịch chuyển "
            "nhờ MaxPooling, tăng mạnh độ chính xác so với toàn bộ nhóm MLP."
        ),
    ),
    ExperimentSpec(
        stt=5,
        name="AC 1.1",
        short_title="CNN Cơ bản (Tuned LR & 15 Epochs)",
        lr=0.0005,
        epochs=15,
        use_augmentation=False,
        use_cosine_scheduler=False,
        label_smoothing=0.0,
        hyperparams_text=(
            "Kiến trúc: 2 lớp Conv2D (32-64, 3x3) + MaxPool + Dense 128 | "
            "Optimizer: Adam (lr=0.0005) | Batch size: 128 | Epochs: 15"
        ),
        base_note=(
            "Giảm learning rate còn 0.0005 và huấn luyện 15 epochs giúp CNN cơ bản tinh chỉnh trọng số ổn định ở giai đoạn cuối, "
            "hạn chế dao động hàm mất mát trên tập Validation."
        ),
    ),
    ExperimentSpec(
        stt=6,
        name="ACD 1.0",
        short_title="CNN + BatchNorm + Dropout(0.25)",
        lr=0.0005,
        epochs=15,
        use_augmentation=False,
        use_cosine_scheduler=False,
        label_smoothing=0.0,
        hyperparams_text=(
            "Kiến trúc: Conv2D(32-64, 3x3) + BatchNorm2d sau mỗi Conv + MaxPool + Dropout(0.25) + Dense(128) | "
            "Optimizer: Adam (lr=0.0005) | Batch size: 128 | Epochs: 15"
        ),
        base_note=(
            "Thêm BatchNorm sau mỗi lớp tích chập cùng Dropout(0.25) giúp chuẩn hóa luồng gradient và tăng khả năng khái quát hóa "
            "trên các chữ số viết mảnh hoặc nét đứt."
        ),
    ),
    ExperimentSpec(
        stt=7,
        name="ACD 1.1",
        short_title="CNN + BN + Dropout + Data Augmentation",
        lr=0.0005,
        epochs=15,
        use_augmentation=True,
        use_cosine_scheduler=False,
        label_smoothing=0.0,
        hyperparams_text=(
            "Kiến trúc: Như ACD 1.0 + Data Augmentation (xoay ±10°, dịch ngang/dọc 10%) trên tập Train | "
            "Optimizer: Adam (lr=0.0005) | Batch size: 128 | Epochs: 15"
        ),
        base_note=(
            "Data Augmentation nhẹ mô phỏng biến thiên góc nghiêng và lệch tâm chữ viết tay thực tế ngoài đời, "
            "tăng độ bền vững của bộ trích xuất đặc trưng trên dữ liệu chưa từng gặp."
        ),
    ),
    ExperimentSpec(
        stt=8,
        name="AE 1.0",
        short_title="Deep CNN 2 Block Kép + GAP",
        lr=0.001,
        epochs=15,
        use_augmentation=False,
        use_cosine_scheduler=False,
        label_smoothing=0.0,
        hyperparams_text=(
            "Kiến trúc: [Conv32-Conv32-Pool] -> [Conv64-Conv64-Pool] (kèm BN, Dropout 0.15) -> GlobalAvgPool -> Dense(128) | "
            "Optimizer: Adam (lr=0.001) | Batch size: 128 | Epochs: 15"
        ),
        base_note=(
            "Kiến trúc 2 block tích chập kép kiểu VGG mở rộng trường tiếp nhận (receptive field), kết hợp GlobalAveragePooling "
            "giảm đột biến số lượng tham số lớp kết nối đầy đủ và hạn chế overfitting."
        ),
    ),
    ExperimentSpec(
        stt=9,
        name="AE 1.1",
        short_title="Deep CNN + Cosine Annealing + Label Smoothing",
        lr=0.001,
        epochs=15,
        use_augmentation=False,
        use_cosine_scheduler=True,
        label_smoothing=0.05,
        hyperparams_text=(
            "Kiến trúc: Deep CNN 2 block kép + GAP | Optimizer: Adam (lr đầu=0.001) + CosineAnnealingLR(T_max=15, eta_min=1e-5) | "
            "Loss: CrossEntropy (Label Smoothing=0.05) | Epochs: 15"
        ),
        base_note=(
            "Cosine Annealing giảm mượt tốc độ học về cuối kết hợp Label Smoothing (0.05) ngăn mô hình quá tự tin (overconfident) "
            "trên các mẫu nhãn mơ hồ, cải thiện chất lượng hiệu chuẩn xác suất."
        ),
    ),
    ExperimentSpec(
        stt=10,
        name="AF 1.0",
        short_title="Lightweight Residual CNN (ResNet-style)",
        lr=0.001,
        epochs=15,
        use_augmentation=True,
        use_cosine_scheduler=True,
        label_smoothing=0.0,
        hyperparams_text=(
            "Kiến trúc: Residual CNN nhẹ (Stem 32 + 3 Residual Blocks [32, 64, 64] có Skip Connection + BN + GAP + Dense 128) | "
            "Data Augmentation (±10°, dịch 10%) + Adam(lr=0.001) + CosineAnnealingLR | Epochs: 15"
        ),
        base_note=(
            "Kiến trúc hiện đại nhất trong chuỗi thử nghiệm: nhánh tắt (Skip Connection) giúp truyền thẳng gradient qua nhiều lớp tích chập, "
            "kết hợp BatchNorm và Data Augmentation đạt độ chính xác và độ ổn định hàng đầu."
        ),
    ),
]


# ============================================================================
# 5. VÒNG LẶP HUẤN LUYỆN, ĐÁNH GIÁ & ĐO THỜI GIAN SUY LUẬN
# ============================================================================
def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate_loss_and_acc(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            total_loss += loss.item() * inputs.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == targets).sum().item()
            total_samples += inputs.size(0)

    return total_loss / total_samples, total_correct / total_samples


def evaluate_on_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Đánh giá độc lập trên tập Test (10.000 ảnh):
    - Thực hiện warm-up trước để ổn định bộ nhớ đệm CPU/GPU
    - Đo chính xác thời gian suy luận trung bình (ms/ảnh)
    - Tính Test Accuracy, Macro F1-Score, lưu xác suất & dự đoán phục vụ phân tích lỗi
    """
    model.eval()

    # Bước 1: Warm-up 5 batch
    with torch.no_grad():
        for i, (inputs, _) in enumerate(test_loader):
            _ = model(inputs.to(device))
            if i >= 4:
                break

    # Bước 2: Đo thời gian suy luận thuần túy trên toàn bộ 10.000 mẫu Test (lặp 3 vòng lấy trung vị ổn định)
    latencies_ms_per_img: List[float] = []
    all_probs_list: List[np.ndarray] = []
    all_preds_list: List[np.ndarray] = []
    all_targets_list: List[np.ndarray] = []

    for run_idx in range(3):
        total_images = 0
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(device)
                logits = model(inputs)
                total_images += inputs.size(0)

                if run_idx == 0:
                    probs = F.softmax(logits, dim=1).cpu().numpy()
                    preds = probs.argmax(axis=1)
                    all_probs_list.append(probs)
                    all_preds_list.append(preds)
                    all_targets_list.append(targets.numpy())

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_sec = time.perf_counter() - t_start
        latencies_ms_per_img.append((elapsed_sec * 1000.0) / total_images)

    y_probs = np.concatenate(all_probs_list, axis=0)
    y_pred = np.concatenate(all_preds_list, axis=0)
    y_true = np.concatenate(all_targets_list, axis=0)

    test_acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    avg_latency_ms = float(np.median(latencies_ms_per_img))

    return {
        "test_accuracy": test_acc,
        "macro_f1": macro_f1,
        "inference_ms_per_image": avg_latency_ms,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_probs": y_probs,
    }


def train_single_experiment(
    spec: ExperimentSpec,
    train_data: Tuple[np.ndarray, np.ndarray],
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Huấn luyện 1 phiên bản mô hình, chọn best checkpoint theo Val Accuracy và chấm trên Test set."""
    set_seed(SEED + spec.stt)

    aug_tf = get_light_augmentation() if spec.use_augmentation else None
    train_dataset = MNISTSubsetDataset(train_data[0], train_data[1], augment_transform=aug_tf)

    gen = torch.Generator()
    gen.manual_seed(SEED + spec.stt)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=gen,
    )

    model = MODEL_BUILDERS[spec.name]().to(device)
    num_params = count_trainable_params(model)

    train_criterion = nn.CrossEntropyLoss(label_smoothing=spec.label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()  # Val loss luôn đo chuẩn không smoothing để đối sánh công bằng
    optimizer = torch.optim.Adam(model.parameters(), lr=spec.lr)

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=spec.epochs, eta_min=1e-5)
        if spec.use_cosine_scheduler
        else None
    )

    print(
        f"\n  [{spec.stt:02d}/10] Bắt đầu huấn luyện {spec.name} - {spec.short_title} "
        f"(params={num_params:,}, epochs={spec.epochs}, lr={spec.lr}, aug={spec.use_augmentation})"
    )

    history: List[Dict[str, float]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    best_state_dict = copy.deepcopy(model.state_dict())

    train_start = time.perf_counter()

    for epoch in range(1, spec.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        current_lr = float(optimizer.param_groups[0]["lr"])

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = train_criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = logits.argmax(dim=1)
            running_correct += (preds == targets).sum().item()
            running_total += inputs.size(0)

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / running_total
        train_acc = running_correct / running_total
        val_loss, val_acc = evaluate_loss_and_acc(model, val_loader, eval_criterion, device)
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "lr": round(current_lr, 7),
                "train_loss": round(float(train_loss), 6),
                "train_accuracy": round(float(train_acc), 6),
                "val_loss": round(float(val_loss), 6),
                "val_accuracy": round(float(val_acc), 6),
                "epoch_seconds": round(float(ep_sec), 3),
            }
        )

        # Cập nhật best checkpoint dựa hoàn toàn trên tập Validation (không đụng tới Test)
        is_better = (val_acc > best_val_acc) or (
            abs(val_acc - best_val_acc) < 1e-9 and val_loss < best_val_loss
        )
        if is_better:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 5 == 0 or epoch == spec.epochs:
            print(
                f"      Epoch {epoch:02d}/{spec.epochs:02d} | lr={current_lr:.6f} | "
                f"train_loss={train_loss:.4f}, train_acc={train_acc*100:.2f}% | "
                f"val_loss={val_loss:.4f}, val_acc={val_acc*100:.2f}% ({ep_sec:.1f}s)"
            )

    total_train_sec = time.perf_counter() - train_start

    # Khôi phục trọng số tốt nhất trên Validation trước khi đánh giá duy nhất 1 lần trên Test
    model.load_state_dict(best_state_dict)
    test_eval = evaluate_on_test_set(model, test_loader, device)

    print(
        f"    => Kết quả {spec.name} (Best Epoch {best_epoch}): "
        f"Val Acc={best_val_acc*100:.2f}% | Test Acc={test_eval['test_accuracy']*100:.2f}% | "
        f"Macro F1={test_eval['macro_f1']:.4f} | Latency={test_eval['inference_ms_per_image']:.4f} ms/ảnh"
    )

    exp_record = {
        "stt": spec.stt,
        "model_name": spec.name,
        "short_title": spec.short_title,
        "trainable_params": num_params,
        "hyperparameters": {
            "optimizer": "Adam",
            "initial_lr": spec.lr,
            "batch_size": BATCH_SIZE,
            "epochs": spec.epochs,
            "data_augmentation": (
                "RandomRotation(±10 deg) + RandomShift(10%)" if spec.use_augmentation else "None"
            ),
            "lr_scheduler": (
                f"CosineAnnealingLR(T_max={spec.epochs}, eta_min=1e-5)"
                if spec.use_cosine_scheduler
                else "Constant"
            ),
            "label_smoothing": spec.label_smoothing,
            "summary_vi": spec.hyperparams_text,
        },
        "best_epoch": best_epoch,
        "best_val_accuracy": round(float(best_val_acc), 6),
        "best_val_loss": round(float(best_val_loss), 6),
        "training_time_seconds": round(float(total_train_sec), 2),
        "test_metrics": {
            "test_accuracy": round(test_eval["test_accuracy"], 6),
            "test_accuracy_percent": round(test_eval["test_accuracy"] * 100.0, 2),
            "macro_f1_score": round(test_eval["macro_f1"], 6),
            "avg_inference_time_ms_per_image": round(test_eval["inference_ms_per_image"], 5),
        },
        "note": spec.base_note,
        "history": history,
    }

    return exp_record, best_state_dict, test_eval


# ============================================================================
# 6. XUẤT BẢNG EXCEL 5 CỘT ĐÚNG CHUẨN CHECKLIST BÀI TẬP LỚN
# ============================================================================
def export_checklist_excel(
    experiments: List[Dict[str, Any]],
    best_model_name: str,
    excel_path: Path,
) -> None:
    """
    Xuất file Excel results/Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx có đúng 5 cột:
    1. STT
    2. Tên mô hình
    3. Thông số (Siêu tham số)
    4. Kết quả đánh giá theo các chỉ số
    5. Chú giải
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Checklist_10_Mo_Hinh"

    headers = [
        "STT",
        "Tên mô hình",
        "Thông số (Siêu tham số)",
        "Kết quả đánh giá theo các chỉ số",
        "Chú giải",
    ]
    ws.append(headers)

    # Định dạng style chuyên nghiệp
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    best_row_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    zebra_fill = PatternFill(start_color="F9FBFD", end_color="F9FBFD", fill_type="solid")

    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    regular_font = Font(name="Calibri", size=11, bold=False, color="000000")
    bold_font = Font(name="Calibri", size=11, bold=True, color="000000")
    best_font = Font(name="Calibri", size=11, bold=True, color="1E6B34")

    thin_side = Side(border_style="thin", color="BFBFBF")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = cell_border
    ws.row_dimensions[1].height = 30

    prev_acc: Optional[float] = None

    for exp in experiments:
        stt = exp["stt"]
        m_name = exp["model_name"]
        short_title = exp["short_title"]
        params_cnt = exp["trainable_params"]
        tm = exp["test_metrics"]

        acc_pct = tm["test_accuracy"] * 100.0
        f1_val = tm["macro_f1_score"]
        lat_ms = tm["avg_inference_time_ms_per_image"]

        col_ten_mo_hinh = f"{m_name} ({short_title})"
        col_thong_so = (
            f"{exp['hyperparameters']['summary_vi']} | "
            f"Số tham số: {params_cnt:,} | Best Epoch: {exp['best_epoch']}/{exp['hyperparameters']['epochs']}"
        )
        col_ket_qua = (
            f"• Test Accuracy: {acc_pct:.2f}%\n"
            f"• Macro F1-Score: {f1_val:.4f}\n"
            f"• Thời gian suy luận TB: {lat_ms:.4f} ms/ảnh"
        )

        delta_str = ""
        if prev_acc is not None:
            diff = acc_pct - prev_acc
            sign = "+" if diff >= 0 else ""
            delta_str = f" (So với bản trước: {sign}{diff:.2f}% Test Acc)."
        prev_acc = acc_pct

        is_best = m_name == best_model_name
        best_badge = (
            " [MÔ HÌNH TỐT NHẤT - Được chọn lưu vào models/best_mnist_model.pt]."
            if is_best
            else ""
        )
        col_chu_giai = f"{exp['note']}{delta_str}{best_badge}"

        row_values = [stt, col_ten_mo_hinh, col_thong_so, col_ket_qua, col_chu_giai]
        ws.append(row_values)

        curr_row = ws.max_row
        ws.row_dimensions[curr_row].height = 62

        for c_idx in range(1, 6):
            cell = ws.cell(row=curr_row, column=c_idx)
            cell.border = cell_border
            if is_best:
                cell.fill = best_row_fill
                cell.font = best_font if c_idx in (1, 2) else regular_font
            else:
                if stt % 2 == 0:
                    cell.fill = zebra_fill
                cell.font = bold_font if c_idx in (1, 2) else regular_font

            if c_idx == 1:
                cell.alignment = Alignment(horizontal="center", vertical="center")
            elif c_idx == 2:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    # Căn độ rộng 5 cột rõ đẹp khi mở trong Excel
    col_widths = {
        1: 8,
        2: 30,
        3: 54,
        4: 38,
        5: 62,
    }
    for col_idx, width in col_widths.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    ws.freeze_panes = "A2"
    wb.save(str(excel_path))


# ============================================================================
# 7. THỐNG KÊ VÀ PHÂN TÍCH LỖI TRÊN TẬP TEST (JSON + CONFUSION MATRIX + 20 MẪU SAI)
# ============================================================================
def generate_error_analysis_and_plots(
    best_model_name: str,
    best_exp_record: Dict[str, Any],
    best_test_eval: Dict[str, Any],
    test_images_uint8: np.ndarray,
    results_dir: Path,
) -> Dict[str, Any]:
    """
    Xuất bộ 3 tài liệu phục vụ mục 'Thống kê và phân tích lỗi' trong Checklist:
    1. results/error_analysis.json
    2. results/confusion_matrix.png
    3. results/misclassified_samples.png (lưới 20 mẫu dự đoán sai điển hình 4x5)
    """
    y_true: np.ndarray = best_test_eval["y_true"]
    y_pred: np.ndarray = best_test_eval["y_pred"]
    y_probs: np.ndarray = best_test_eval["y_probs"]

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    cls_report = classification_report(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), output_dict=True, digits=6
    )

    mis_indices = np.where(y_true != y_pred)[0]
    correct_indices = np.where(y_true == y_pred)[0]

    pred_confidences = y_probs[np.arange(len(y_pred)), y_pred]
    true_confidences = y_probs[np.arange(len(y_true)), y_true]

    # Thống kê Top cặp nhầm lẫn (True -> Predicted)
    confused_pairs: List[Dict[str, Any]] = []
    for i in range(NUM_CLASSES):
        row_total = int(cm[i].sum())
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                cnt = int(cm[i, j])
                confused_pairs.append(
                    {
                        "true_digit": i,
                        "predicted_digit": j,
                        "count": cnt,
                        "share_of_total_errors_percent": round(
                            (cnt / max(1, len(mis_indices))) * 100.0, 2
                        ),
                        "class_error_rate_percent": round((cnt / max(1, row_total)) * 100.0, 3),
                    }
                )
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    # Thống kê chi tiết từng chữ số 0..9
    per_digit_stats: Dict[str, Any] = {}
    for d in range(NUM_CLASSES):
        rep_d = cls_report[str(d)]
        total_d = int(cm[d].sum())
        correct_d = int(cm[d, d])
        errors_d = total_d - correct_d
        per_digit_stats[str(d)] = {
            "support": total_d,
            "correct": correct_d,
            "misclassified": errors_d,
            "accuracy_percent": round((correct_d / max(1, total_d)) * 100.0, 3),
            "precision": round(float(rep_d["precision"]), 5),
            "recall": round(float(rep_d["recall"]), 5),
            "f1_score": round(float(rep_d["f1-score"]), 5),
        }

    # Chọn 20 mẫu dự đoán sai điển hình (ưu tiên đa dạng các cặp nhầm lẫn phổ biến + độ tự tin cao)
    mis_records = []
    for idx in mis_indices:
        mis_records.append(
            {
                "test_index": int(idx),
                "true_label": int(y_true[idx]),
                "predicted_label": int(y_pred[idx]),
                "predicted_confidence": float(pred_confidences[idx]),
                "true_class_probability": float(true_confidences[idx]),
            }
        )
    # Sắp xếp giảm dần theo độ tự tin dự đoán sai (những ca nhầm lẫn "điển hình" & thách thức nhất)
    mis_records_sorted = sorted(
        mis_records, key=lambda r: r["predicted_confidence"], reverse=True
    )

    selected_20: List[Dict[str, Any]] = []
    used_indices = set()
    # Trước hết lấy đại diện từ các cặp nhầm lẫn phổ biến nhất để lưới 20 mẫu phản ánh toàn diện các kiểu lỗi
    for pair in confused_pairs[:12]:
        t_d, p_d = pair["true_digit"], pair["predicted_digit"]
        for rec in mis_records_sorted:
            if (
                rec["true_label"] == t_d
                and rec["predicted_label"] == p_d
                and rec["test_index"] not in used_indices
            ):
                selected_20.append(rec)
                used_indices.add(rec["test_index"])
                break
        if len(selected_20) >= 20:
            break

    # Điền tiếp các mẫu sai có độ tự tin cao nhất cho đủ đúng 20 mẫu (hoặc tối đa số lỗi nếu < 20)
    target_sample_count = min(20, len(mis_records_sorted))
    for rec in mis_records_sorted:
        if len(selected_20) >= target_sample_count:
            break
        if rec["test_index"] not in used_indices:
            selected_20.append(rec)
            used_indices.add(rec["test_index"])

    error_report = {
        "evaluated_model": best_model_name,
        "short_title": best_exp_record["short_title"],
        "test_set_size": int(len(y_true)),
        "total_correct": int(len(correct_indices)),
        "total_misclassified": int(len(mis_indices)),
        "test_accuracy": round(float(len(correct_indices) / len(y_true)), 6),
        "test_accuracy_percent": round(float(len(correct_indices) / len(y_true)) * 100.0, 2),
        "test_error_rate_percent": round(float(len(mis_indices) / len(y_true)) * 100.0, 2),
        "macro_f1_score": best_exp_record["test_metrics"]["macro_f1_score"],
        "avg_inference_time_ms_per_image": best_exp_record["test_metrics"][
            "avg_inference_time_ms_per_image"
        ],
        "confidence_statistics": {
            "mean_confidence_on_correct": round(
                float(pred_confidences[correct_indices].mean()), 5
            ),
            "mean_confidence_on_misclassified": round(
                float(pred_confidences[mis_indices].mean()) if len(mis_indices) > 0 else 0.0, 5
            ),
            "median_confidence_on_misclassified": round(
                float(np.median(pred_confidences[mis_indices])) if len(mis_indices) > 0 else 0.0, 5
            ),
            "high_confidence_errors_over_80pct": int(
                (pred_confidences[mis_indices] >= 0.80).sum()
            )
            if len(mis_indices) > 0
            else 0,
        },
        "top_10_confused_digit_pairs": confused_pairs[:10],
        "per_digit_performance": per_digit_stats,
        "confusion_matrix": cm.tolist(),
        "typical_20_misclassified_samples": [
            {
                "rank": i + 1,
                "test_index": r["test_index"],
                "true_label": r["true_label"],
                "predicted_label": r["predicted_label"],
                "predicted_confidence": round(r["predicted_confidence"], 4),
                "true_class_probability": round(r["true_class_probability"], 4),
            }
            for i, r in enumerate(selected_20)
        ],
        "key_insights_vi": [
            (
                f"Mô hình {best_model_name} đạt độ chính xác {len(correct_indices)/len(y_true)*100:.2f}% "
                f"trên 10.000 ảnh Test độc lập (chỉ sai {len(mis_indices)} mẫu)."
            ),
            (
                f"Các cặp nhầm lẫn nhiều nhất tập trung ở các chữ số có hình thái nét viết tay gần giống nhau: "
                + ", ".join(
                    f"{p['true_digit']} -> {p['predicted_digit']} ({p['count']} ca)"
                    for p in confused_pairs[:5]
                )
                + "."
            ),
            (
                "Độ tự tin trung bình trên mẫu đoán đúng đạt mức rất cao "
                f"({pred_confidences[correct_indices].mean()*100:.2f}%), trong khi trên mẫu đoán sai thấp hơn rõ rệt "
                f"({(pred_confidences[mis_indices].mean()*100 if len(mis_indices) else 0):.2f}%), cho thấy phân phối xác suất đầu ra đáng tin cậy."
            ),
        ],
    }

    # 1. Lưu results/error_analysis.json
    err_json_path = results_dir / "error_analysis.json"
    with open(err_json_path, "w", encoding="utf-8") as f:
        json.dump(error_report, f, ensure_ascii=False, indent=2)

    # 2. Vẽ results/confusion_matrix.png
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), dpi=220)

    # Panel trái: Số lượng mẫu tuyệt đối (dùng thang màu log nhẹ để làm nổi bật cả các ô lỗi nhỏ 1-5 mẫu)
    cm_display = cm.astype(float)
    annot_counts = np.empty_like(cm, dtype=object)
    for r in range(NUM_CLASSES):
        for c in range(NUM_CLASSES):
            annot_counts[r, c] = f"{cm[r, c]}"

    sns.heatmap(
        np.log1p(cm_display),
        annot=annot_counts,
        fmt="",
        cmap="Blues",
        cbar=False,
        linewidths=0.6,
        linecolor="#E0E0E0",
        square=True,
        ax=axes[0],
        annot_kws={"size": 10, "weight": "bold"},
    )
    axes[0].set_title(
        f"Ma trận Nhầm lẫn (Số lượng mẫu)\nMô hình: {best_model_name} | Tổng: 10.000 ảnh Test",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    axes[0].set_xlabel("Nhãn Dự đoán (Predicted Digit)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Nhãn Thực tế (True Digit)", fontsize=11, fontweight="bold")

    # Panel phải: Ma trận lỗi ngoài đường chéo (Off-diagonal Error Matrix) giúp nhìn cực rõ cặp chữ số bị nhầm
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    annot_err = np.empty_like(off_diag, dtype=object)
    for r in range(NUM_CLASSES):
        for c in range(NUM_CLASSES):
            if r == c:
                annot_err[r, c] = "—"
            elif off_diag[r, c] == 0:
                annot_err[r, c] = "0"
            else:
                annot_err[r, c] = f"{off_diag[r, c]}"

    sns.heatmap(
        off_diag,
        annot=annot_err,
        fmt="",
        cmap="OrRd",
        cbar=True,
        linewidths=0.6,
        linecolor="#E0E0E0",
        square=True,
        ax=axes[1],
        annot_kws={"size": 10, "weight": "bold"},
    )
    axes[1].set_title(
        f"Phân bố Lỗi Ngoài Đường chéo (Tổng lỗi: {len(mis_indices)} mẫu)\n"
        f"Test Accuracy: {len(correct_indices)/len(y_true)*100:.2f}% | Macro F1: {best_exp_record['test_metrics']['macro_f1_score']:.4f}",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    axes[1].set_xlabel("Nhãn Dự đoán Sai (Predicted Digit)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Nhãn Thực tế (True Digit)", fontsize=11, fontweight="bold")

    fig.suptitle(
        "PHÂN TÍCH MA TRẬN NHẦM LẪN TRÊN TẬP TEST MNIST",
        fontsize=14.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    cm_png_path = results_dir / "confusion_matrix.png"
    fig.savefig(str(cm_png_path), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 3. Vẽ results/misclassified_samples.png (Lưới 4x5 = 20 mẫu dự đoán sai điển hình)
    n_rows, n_cols = 4, 5
    fig2, axes2 = plt.subplots(n_rows, n_cols, figsize=(13.5, 11.2), dpi=220)
    axes2_flat = axes2.flatten()

    for plot_idx in range(n_rows * n_cols):
        ax = axes2_flat[plot_idx]
        if plot_idx < len(selected_20):
            rec = selected_20[plot_idx]
            idx = rec["test_index"]
            img = test_images_uint8[idx].astype(np.float32) / 255.0
            t_lbl = rec["true_label"]
            p_lbl = rec["predicted_label"]
            p_conf = rec["predicted_confidence"] * 100.0
            t_prob = rec["true_class_probability"] * 100.0

            ax.imshow(img, cmap="gray_r", vmin=0.0, vmax=1.0)
            ax.set_title(
                f"#{idx} | Thực: {t_lbl} → Đoán: {p_lbl}\n"
                f"Conf({p_lbl}): {p_conf:.1f}% | P({t_lbl}): {t_prob:.1f}%",
                fontsize=9.5,
                fontweight="bold",
                color="#B22222",
                pad=5,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#D9534F")
                spine.set_linewidth(1.2)
        else:
            ax.axis("off")

    fig2.suptitle(
        f"20 MẪU DỰ ĐOÁN SAI ĐIỂN HÌNH TRÊN TẬP TEST MNIST — MÔ HÌNH {best_model_name}\n"
        f"(Tổng số lỗi: {len(mis_indices)}/10.000 ảnh | Tỷ lệ lỗi: {len(mis_indices)/len(y_true)*100:.2f}%)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    mis_png_path = results_dir / "misclassified_samples.png"
    fig2.savefig(str(mis_png_path), dpi=220, bbox_inches="tight")
    plt.close(fig2)

    return error_report


# ============================================================================
# 8. HÀM CHÍNH (MAIN PIPELINE)
# ============================================================================
def main() -> None:
    overall_t0 = time.perf_counter()
    set_seed(SEED)

    # Tận dụng tối ưu các nhân vật lý của CPU khi không có GPU CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        cpu_cores = os.cpu_count() or 4
        torch.set_num_threads(max(1, min(8, cpu_cores // 2 + 2)))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("DỰ ÁN NHẬN DẠNG CHỮ SỐ VIẾT TAY MNIST - CHUỖI 10 THÍ NGHIỆM (A 1.0 -> AF 1.0)")
    print(f"Thiết bị thực thi: {device} | PyTorch: {torch.__version__} | Threads: {torch.get_num_threads()}")
    print("=" * 80)

    # Bước 1: Tải & chia dữ liệu MNIST
    mnist_bundle = load_and_split_mnist(DATA_DIR, seed=SEED)
    train_x, train_y = mnist_bundle["train"]
    val_x, val_y = mnist_bundle["val"]
    test_x, test_y = mnist_bundle["test"]

    val_dataset = MNISTSubsetDataset(val_x, val_y, augment_transform=None)
    test_dataset = MNISTSubsetDataset(test_x, test_y, augment_transform=None)

    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=0)

    # Bước 2: Huấn luyện tuần tự 10 phiên bản mô hình
    print("\n[2/5] Bắt đầu huấn luyện và đánh giá lần lượt 10 mô hình theo Checklist...")
    all_experiment_records: List[Dict[str, Any]] = []
    best_global_name: str = ""
    best_global_val_acc: float = -1.0
    best_global_val_loss: float = float("inf")
    best_global_state_dict: Optional[Dict[str, torch.Tensor]] = None
    best_global_record: Optional[Dict[str, Any]] = None
    best_global_test_eval: Optional[Dict[str, Any]] = None

    for spec in EXPERIMENT_SPECS:
        exp_record, state_dict, test_eval = train_single_experiment(
            spec=spec,
            train_data=(train_x, train_y),
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
        )
        all_experiment_records.append(exp_record)

        # Chọn mô hình tốt nhất toàn cục dựa trên Validation Accuracy (Zero Test Leakage!)
        v_acc = exp_record["best_val_accuracy"]
        v_loss = exp_record["best_val_loss"]
        is_global_best = (v_acc > best_global_val_acc) or (
            abs(v_acc - best_global_val_acc) < 1e-9 and v_loss < best_global_val_loss
        )
        if is_global_best:
            best_global_val_acc = v_acc
            best_global_val_loss = v_loss
            best_global_name = spec.name
            best_global_state_dict = state_dict
            best_global_record = exp_record
            best_global_test_eval = test_eval

    assert best_global_state_dict is not None
    assert best_global_record is not None
    assert best_global_test_eval is not None

    # Bước 3: Lưu trọng số tốt nhất và toàn bộ lịch sử huấn luyện
    print(f"\n[3/5] Đang lưu mô hình tốt nhất ({best_global_name}) và lịch sử thực nghiệm...")
    best_model_path = MODELS_DIR / "best_mnist_model.pt"
    torch.save(
        {
            "model_name": best_global_name,
            "short_title": best_global_record["short_title"],
            "architecture_class": MODEL_BUILDERS[best_global_name].__name__,
            "input_shape": [1, 28, 28],
            "pixel_normalization": "[0.0, 1.0]",
            "num_classes": NUM_CLASSES,
            "best_epoch": best_global_record["best_epoch"],
            "best_val_accuracy": best_global_record["best_val_accuracy"],
            "test_metrics": best_global_record["test_metrics"],
            "hyperparameters": best_global_record["hyperparameters"],
            "model_state_dict": best_global_state_dict,
        },
        str(best_model_path),
    )

    total_runtime_sec = round(time.perf_counter() - overall_t0, 2)
    experiments_payload = {
        "project": "Nhận dạng chữ số viết tay trên bộ dữ liệu thực tế MNIST (10 phiên bản mô hình)",
        "framework": f"PyTorch {torch.__version__}",
        "device": str(device),
        "seed": SEED,
        "total_runtime_seconds": total_runtime_sec,
        "dataset_info": mnist_bundle["meta"],
        "best_model_summary": {
            "selection_criterion": "Highest Validation Accuracy (tie-breaker: Lowest Validation Loss)",
            "model_name": best_global_name,
            "short_title": best_global_record["short_title"],
            "weights_path": "models/best_mnist_model.pt",
            "best_val_accuracy": best_global_record["best_val_accuracy"],
            "test_metrics": best_global_record["test_metrics"],
        },
        "experiments": all_experiment_records,
    }

    experiments_json_path = RESULTS_DIR / "experiments.json"
    with open(experiments_json_path, "w", encoding="utf-8") as f:
        json.dump(experiments_payload, f, ensure_ascii=False, indent=2)

    # Bước 4: Xuất file Excel 5 cột chuẩn Checklist
    print("[4/5] Đang xuất bảng Excel 5 cột results/Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx...")
    excel_path = RESULTS_DIR / "Bang_Mo_Ta_Mo_Hinh_Checklist.xlsx"
    export_checklist_excel(all_experiment_records, best_global_name, excel_path)

    # Bước 5: Xuất báo cáo phân tích lỗi và biểu đồ trên tập Test
    print("[5/5] Đang xuất báo cáo phân tích lỗi (JSON, Confusion Matrix, 20 mẫu dự đoán sai)...")
    err_report = generate_error_analysis_and_plots(
        best_model_name=best_global_name,
        best_exp_record=best_global_record,
        best_test_eval=best_global_test_eval,
        test_images_uint8=test_x,
        results_dir=RESULTS_DIR,
    )

    # In bảng tóm tắt cuối cùng ra màn hình console
    print("\n" + "=" * 95)
    print("BẢNG TỔNG HỢP KẾT QUẢ 10 PHIÊN BẢN MÔ HÌNH TRÊN TẬP TEST MNIST (10.000 ẢNH)")
    print("=" * 95)
    summary_rows = []
    for rec in all_experiment_records:
        tm = rec["test_metrics"]
        summary_rows.append(
            {
                "STT": rec["stt"],
                "Mô hình": rec["model_name"],
                "Tham số": f"{rec['trainable_params']:,}",
                "Val Acc (%)": f"{rec['best_val_accuracy']*100:.2f}",
                "Test Acc (%)": f"{tm['test_accuracy']*100:.2f}",
                "Macro F1": f"{tm['macro_f1_score']:.4f}",
                "Latency (ms/ảnh)": f"{tm['avg_inference_time_ms_per_image']:.4f}",
                "Best?": "★ BEST" if rec["model_name"] == best_global_name else "",
            }
        )
    df_summary = pd.DataFrame(summary_rows)
    print(df_summary.to_string(index=False))
    print("=" * 95)
    print(f"Mô hình xuất sắc nhất : {best_global_name} ({best_global_record['short_title']})")
    print(
        f"Test Accuracy         : {best_global_record['test_metrics']['test_accuracy']*100:.2f}% "
        f"(Chỉ sai {err_report['total_misclassified']}/10.000 mẫu)"
    )
    print(f"Macro F1-Score        : {best_global_record['test_metrics']['macro_f1_score']:.4f}")
    print(f"Tổng thời gian chạy   : {total_runtime_sec:.1f} giây")
    print("Các file đã xuất thành công:")
    print(f"  1. {best_model_path}")
    print(f"  2. {experiments_json_path}")
    print(f"  3. {excel_path}")
    print(f"  4. {RESULTS_DIR / 'error_analysis.json'}")
    print(f"  5. {RESULTS_DIR / 'confusion_matrix.png'}")
    print(f"  6. {RESULTS_DIR / 'misclassified_samples.png'}")
    print("=" * 95)


if __name__ == "__main__":
    main()
