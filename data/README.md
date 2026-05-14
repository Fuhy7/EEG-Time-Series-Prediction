# Data

`eeg_brainwaves_1hour.csv` 是本项目的示例 EEG 数据文件。

数据列说明：

- `timestamp`：采集时间戳，可选
- `delta`
- `theta`
- `low_alpha`
- `high_alpha`
- `low_beta`
- `high_beta`
- `low_gamma`
- `mid_gamma`

模型训练和预测时会自动忽略 `timestamp`，并对 8 个 EEG 波段做 Min-Max 标准化。
