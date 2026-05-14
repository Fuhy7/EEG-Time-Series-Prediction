"""EEG 数据预处理工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

CHANNELS = [
    "delta", "theta", "low_alpha", "high_alpha",
    "low_beta", "high_beta", "low_gamma", "mid_gamma",
]


def load_eeg_csv(csv_path: str | Path) -> tuple[pd.DataFrame, MinMaxScaler, np.ndarray]:
    """读取 EEG CSV，去除 timestamp，并进行 Min-Max 标准化。"""
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["timestamp"], errors="ignore")
    missing = [c for c in CHANNELS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少 EEG 通道列: {missing}")
    df = df[CHANNELS]
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df)
    return df, scaler, scaled


def create_sequences(data: np.ndarray, seq_len: int = 10, flatten: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """用滑动窗口构建时间序列样本。

    Args:
        data: shape=(n_samples, n_features) 的标准化数据。
        seq_len: 历史窗口长度。
        flatten: ESN 通常需要二维输入，可设为 True。
    """
    X, y = [], []
    for i in range(len(data) - seq_len):
        seq_x = data[i : i + seq_len]
        X.append(seq_x.flatten() if flatten else seq_x)
        y.append(data[i + seq_len])
    return np.asarray(X), np.asarray(y)
