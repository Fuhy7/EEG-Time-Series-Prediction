"""模型评估工具。"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .preprocessing import CHANNELS


def regression_metrics(y_true, y_pred, model_name: str = "Model") -> pd.DataFrame:
    """按 EEG 通道计算 MSE 和 MAE。"""
    rows = []
    for idx, channel in enumerate(CHANNELS):
        rows.append({
            "model": model_name,
            "channel": channel,
            "mse": mean_squared_error(y_true[:, idx], y_pred[:, idx]),
            "mae": mean_absolute_error(y_true[:, idx], y_pred[:, idx]),
        })
    return pd.DataFrame(rows)
