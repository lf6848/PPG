# 论文与代码的对应关系

| 研究入口 | 复现内容 | 本地验证边界 |
|---|---|---|
| [Charlton 等，2022](https://doi.org/10.1088/1361-6579/ac826d) · [HR](../ppg/configs/papers/HR.json) | MSPTD 多尺度检测、峰谷和中幅点、心率、双 ECG 候选与对齐评价 | 依照课件固定的上游代码路径，有限波形分支。教学发布门控和论文评价分别保留。核对了原课件单记录结果 |
| Karlen 等，2013，*Multiparameter Respiratory Rate Estimation From the Photoplethysmogram* · [B](../ppg/configs/papers/B.json) | IMS、RIAV、RIIV、RIFV、FFT、Smart Fusion | 使用 RRest 的 IMS 公开实现和 Berger 原理重建。现有 BIDMC 记录无法替代原论文 CapnoBase 实验 |

F、R、C、S 系列与 MSPTD_RR 均为项目实验。若需要比较不同论文，建议新增独立配置，记录输入、预处理、检测器、提取通路、估计、质量、融合、参考构造、评价分母、已核对内容和剩余差异。共用实现保留在所属模块。

[来源与许可证](../NOTICE.md) · [实验配置](experiments.md) · [回归验证](validation.md)
