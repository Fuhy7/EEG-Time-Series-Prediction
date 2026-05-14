import tempfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import load_model

from src.preprocessing import CHANNELS, create_sequences, load_eeg_csv

st.set_page_config(page_title="EEG 多模型预测对比平台", layout="wide")
st.title("EEG 多模型时序预测对比平台")
st.caption("基于 ESN、LSTM 与 Transformer 的 EEG 多通道预测与可视化分析")

MODEL_DIR = Path("saved_models")
SEQ_LEN = 10
TEST_SPLIT = 0.2

uploaded_file = st.file_uploader("上传 EEG CSV 文件", type="csv")

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_csv_path = Path(tmp_file.name)

    try:
        df, _, scaled = load_eeg_csv(tmp_csv_path)
    except Exception as exc:
        st.error(f"数据读取失败：{exc}")
        st.stop()

    st.subheader("数据预览")
    st.dataframe(df.head(), use_container_width=True)

    selected_channel = st.selectbox("选择要对比的 EEG 波段", CHANNELS, index=CHANNELS.index("mid_gamma"))
    selected_models = st.multiselect(
        "选择模型", ["ESN", "LSTM", "Transformer"], default=["ESN", "LSTM", "Transformer"]
    )

    if st.button("开始预测", type="primary"):
        X, y = create_sequences(scaled, seq_len=SEQ_LEN)
        split_idx = int(len(X) * (1 - TEST_SPLIT))
        X_test = X[split_idx:]
        y_test = y[split_idx:]
        channel_idx = CHANNELS.index(selected_channel)

        results = {}
        with st.spinner("正在加载模型并预测..."):
            if "ESN" in selected_models:
                reservoir = joblib.load(MODEL_DIR / "esn_reservoir.pkl")
                readout = joblib.load(MODEL_DIR / "esn_readout.pkl")
                X_esn = X_test.reshape(X_test.shape[0], -1)
                results["ESN"] = readout.run(reservoir.run(X_esn))

            if "LSTM" in selected_models:
                lstm_model = load_model(MODEL_DIR / "lstm_model.h5", compile=False)
                results["LSTM"] = lstm_model.predict(X_test)

            if "Transformer" in selected_models:
                transformer_model = load_model(MODEL_DIR / "transformer_model.h5", compile=False)
                results["Transformer"] = transformer_model.predict(X_test)

        st.success("预测完成")

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(y_test[:, channel_idx], label="True", linewidth=2)
        for model_name, y_pred in results.items():
            ax.plot(y_pred[:, channel_idx], label=model_name, linestyle="--")
        ax.set_title(f"{selected_channel} 波段预测对比")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Normalized value")
        ax.legend()
        st.pyplot(fig)

        metrics = []
        for model_name, y_pred in results.items():
            metrics.append({
                "模型": model_name,
                "MSE": mean_squared_error(y_test[:, channel_idx], y_pred[:, channel_idx]),
                "MAE": mean_absolute_error(y_test[:, channel_idx], y_pred[:, channel_idx]),
            })
        metrics_df = pd.DataFrame(metrics)
        st.subheader("MSE / MAE 指标")
        st.dataframe(metrics_df, use_container_width=True)

        st.subheader("下载预测结果")
        for model_name, y_pred in results.items():
            pred_df = pd.DataFrame(y_pred, columns=CHANNELS)
            st.download_button(
                f"下载 {model_name} 预测结果",
                pred_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{model_name.lower()}_prediction.csv",
                mime="text/csv",
            )
else:
    st.info("请上传包含 8 个 EEG 波段列的 CSV 文件。示例数据位于 `data/eeg_brainwaves_1hour.csv`。")
