"""LSTM 模型定义。"""

from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential


def build_lstm(input_shape, output_dim: int = 8):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.1),
        LSTM(64),
        Dense(64, activation="gelu"),
        Dense(output_dim),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model
