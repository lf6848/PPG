# 论文与代码的对应关系

| 研究入口 | 复现内容 | 本地验证边界 |
|---|---|---|
| [Charlton 等，2022](https://doi.org/10.1088/1361-6579/ac826d) · [HR](../ppg/configs/papers/HR.json) | MSPTD 多尺度检测、峰谷和中幅点、心率、双 ECG 候选与对齐评价 | 依照课件固定的上游代码路径，有限波形分支。教学发布门控和论文评价分别保留。核对了原课件单记录结果 |
| Karlen 等，2013，*Multiparameter Respiratory Rate Estimation From the Photoplethysmogram* · [B](../ppg/configs/papers/B.json) | IMS、RIAV、RIIV、RIFV、FFT、Smart Fusion | 使用 RRest 的 IMS 公开实现和 Berger 原理重建。现有 BIDMC 记录无法替代原论文 CapnoBase 实验 |
| [Pimentel 等，2017](https://doi.org/10.1109/TBME.2016.2613124)，*Toward a Robust Estimation of Respiratory Rate From Pulse Oximeters* · [32 秒](../ppg/configs/papers/Pimentel32.json) · [64 秒](../ppg/configs/papers/Pimentel64.json) | 三路 4 Hz 插值、双检测器 SQI、多阶 Burg AR 与幅度谱中位数 | 复现核心算法，使用仓库检测器，本地 BIDMC 开发记录验证 |

## Pimentel 2017 的复现范围

| 原文 | 实现与重建假设 |
|---|---|
| II-A、图 2，逐搏调制 | RIIV 公式下标与文字有冲突，按文字和图取峰值。RIAV 读配对前谷到峰的高度。RIFV 按左峰时刻记录后续间期，三路都用[线性插值](../ppg/extraction/modulation.py)。 |
| III-A，峰谷与质量 | 作者引用 Li [18]、Zong [19]。本次用已有 [IMS 与 MSPTD](../ppg/beat_detection/detect.py) 替代。125 Hz PPG 经 300 Hz IMS 分割，另一路从 100 Hz 滤波信号取 MSPTD 峰，无 HR 外窗门控。IMS 原始伪差仍可查看，未额外用于拒报。 |
| III-A，SQI | [评分器](../ppg/quality/pimentel.py)按绝对时差 ≤ 150 ms 顺序一对一匹配。原文未给冲突规则和滞回阈值。用全记录 P95 与 P5 之差的 0.5% 作锚点允许偏差，越界更新锚点，首末样本相距 ≥ 0.2 秒的稳定段计为平线。此掩码与 IMS 的严格等值段分别保留。 |
| III-B，式 (1) 和图 2 | [Burg](../ppg/estimation/burg.py) 使用逐窗总体标准差，不外推，不填缺。原文未给频率点数，选每周期 2400 格，仅读取 4–65 brpm，步距 0.1 brpm。按[所有模型的幅度中位数](../ppg/fusion/ar_median.py)在带内取最大值，允许边界获选。 |
| IV，评价 | 32/3 秒与 64/6 秒分别为窗长/步长。沿用仓库双标注和预热评价，见[验证结果](validation.md)。未重做完整 53 条 BIDMC、42 条 CapnoBase 或论文对照算法，不能据此声称复得表 I。 |

F、R、C、S 系列与 MSPTD_RR 均为项目实验。若需要比较不同论文，建议新增独立配置，记录输入、预处理、检测器、提取通路、估计、质量、融合、参考构造、评价分母、已核对内容和剩余差异。共用实现保留在所属模块。

原文 p.1918 第 III-B 节描述中位谱最大幅度峰，IV-B 节明确 4–65 brpm 以及两组窗长和步长，未给出频带边界的局部极大值判定细节。保留原配置的闭区间最大值实现。`Pimentel32Local` 和 `Pimentel64Local` 是本仓库的[局部峰实验](algorithms.md#局部峰实验)，独立于论文预设。

`Pimentel32LocalHP` 与 `Pimentel64LocalHP` 是在 Local 基础上增加的[离线高通实验](experiments.md#调制高通与局部峰)。III-A 明确了三路线性插值与标准化，没有给出对 4 Hz 调制序列做高通的步骤。这里将单向截止频率设在搜索下限，检验带内低频误选的变化。保留论文预设和 Local 预设用于对照。

[来源与许可证](../NOTICE.md) · [实验配置](experiments.md) · [回归验证](validation.md)
