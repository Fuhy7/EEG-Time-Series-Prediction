# 论文摘要：基于机器学习的 EEG 时序信号预测研究

本项目研究 EEG 多通道时序信号预测问题，围绕脑电数据采集、预处理、模型训练、预测对比和可视化展示构建完整系统。

## 核心流程

1. 使用 ThinkGear 脑电波传感器采集 EEG 数据。
2. 解析并保存 delta、theta、low alpha、high alpha、low beta、high beta、low gamma、mid gamma 八个脑电波段。
3. 对数据进行 Min-Max 标准化。
4. 使用滑动窗口构建时间序列输入。
5. 分别训练 ESN、LSTM 和 Transformer 模型。
6. 使用 MSE 和 MAE 评价预测效果。
7. 通过 Streamlit 平台展示真实值与预测值对比曲线，并支持下载预测结果。

## 主要结论

- LSTM 在多个 EEG 波段上表现较稳定，适合短期和中长期时序关系建模。
- ESN 结构轻量、训练速度快，在部分高频波段中具有优势。
- Transformer 能捕捉全局依赖，但在小规模 EEG 数据上需要控制模型复杂度。
