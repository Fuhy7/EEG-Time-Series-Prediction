# EEG-Time-Series-Prediction

基于机器学习 / 深度学习的 EEG 时序信号预测项目。项目围绕多通道 EEG 数据，比较 **ESN（Echo State Network）**、**LSTM（Long Short-Term Memory）** 与 **Transformer** 在脑电时序预测任务中的表现，并提供基于 **Streamlit** 的可视化对比平台。

## 项目简介

本项目用于对 EEG 脑电波段数据进行时间序列预测。系统支持数据预处理、滑动窗口序列构建、多模型训练、预测结果对比、误差指标计算和预测结果下载。

支持的 EEG 波段包括：

- `delta`
- `theta`
- `low_alpha`
- `high_alpha`
- `low_beta`
- `high_beta`
- `low_gamma`
- `mid_gamma`

模型评估指标包括：

- MSE：Mean Squared Error，均方误差
- MAE：Mean Absolute Error，平均绝对误差

## 项目结构

```text
EEG-Time-Series-Prediction/
├── app.py                         # Streamlit 可视化预测平台入口
├── requirements.txt               # Python 依赖
├── .gitignore
├── LICENSE                        # MIT License
├── data/
│   ├── eeg_brainwaves_1hour.csv   # 示例 EEG 数据
│   └── README.md
├── saved_models/                  # 已训练的小模型文件
├── src/
│   ├── preprocessing.py           # 数据读取、标准化、滑动窗口构建
│   ├── evaluate.py                # MSE / MAE 评估工具
│   ├── models/                    # 模型结构定义
│   └── training/                  # 规范化训练脚本
├── experiments/                   # 原始实验脚本与不同优化版本
├── results/
│   └── model_compare_results.csv  # 模型对比结果示例
├── assets/
│   └── screenshots/               # 示例图与结果截图
└── docs/
    └── paper_summary.md           # 论文内容摘要
```

## 环境要求

建议使用 Python 3.9。

```bash
conda create -n eeg-prediction python=3.9
conda activate eeg-prediction
pip install -r requirements.txt
```

## 快速开始

### 1. 启动可视化平台

```bash
streamlit run app.py
```

打开页面后，上传 `data/eeg_brainwaves_1hour.csv` 或同格式 EEG 数据文件，选择 EEG 波段与模型，即可查看真实值与预测值对比曲线、MSE/MAE 指标，并下载预测结果。

### 2. 训练模型

训练 ESN：

```bash
python -m src.training.train_esn --data data/eeg_brainwaves_1hour.csv
```

训练 LSTM：

```bash
python -m src.training.train_lstm --data data/eeg_brainwaves_1hour.csv
```

训练 Transformer：

```bash
python -m src.training.train_transformer --data data/eeg_brainwaves_1hour.csv
```

训练后的模型默认保存到 `saved_models/`。

## 数据格式

CSV 文件应包含以下 EEG 波段列，可以包含 `timestamp` 列，程序会自动忽略：

```text
timestamp,delta,theta,low_alpha,high_alpha,low_beta,high_beta,low_gamma,mid_gamma
```

## 模型说明

### ESN

ESN 使用储备池动态系统对输入序列进行高维非线性映射，再通过 Ridge Readout 完成多通道预测。该模型训练速度较快，适合快速实验和实时信号场景。

### LSTM

LSTM 通过门控机制建模时序依赖关系，适合捕捉 EEG 信号中的局部与中长期变化。本项目保留了普通 LSTM 与 Autoencoder + LSTM 实验版本。

### Transformer

Transformer 使用多头注意力机制和位置编码建模全局依赖关系。实验版本中还包含 Gated Attention 结构，用于在注意力输出和残差输入之间进行自适应融合。

## 示例结果

结果图和对比图可在 `assets/screenshots/` 中查看。

## 参考论文

本项目对应论文：**《基于机器学习的 EEG 时序信号预测研究》**。

## License

This project is licensed under the MIT License.
