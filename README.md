# PPG 心率与呼吸率算法库

用同一条 PPG 对比不同心搏检测器、呼吸调制方式和融合规则。项目包含 MSPTD 心率、Karlen FFT 呼吸率、Pimentel 多阶 Burg AR 呼吸率及相关实验。每套实验由 JSON 选择已有算法，保留中间波形、候选峰、质量指标和拒报原因。

**[新增与修改算法指南](CONTRIBUTING.md)** · [模块与算法清单](docs/algorithms.md) · [配置与扩展方法](docs/experiments.md) · [回归验证与结果](docs/validation.md) · [论文与实现](docs/papers.md)

```mermaid
flowchart LR
    A[PPG] --> P[预处理与原始平线]
    P --> B[IMS 或 MSPTD]
    B --> H[中幅点与心率]
    B --> E[RIAV / RIIV / RIFV]
    E --> T[FFT 单值 / 候选 / 完整谱]
    B --> S[双检测器 SQI]
    S --> A[多阶 Burg AR]
    E --> L[可选调制高通]
    L --> A
    A --> M[54 张幅度谱逐频点中位数]
    M --> V
    T --> Q[六项 RQI]
    T --> F[融合]
    Q --> F
    F --> V[离线评价]
    H --> V
    R[呼吸标注或 ECG 参考] --> V
```

## 第一次运行

在仓库根目录使用 Python 3.10 或以上版本。默认使用合成波形，无需下载数据。

```bash
python -m pip install -e .
python -m ppg HR B C S0 SP SQ
python -m ppg Pimentel32 Pimentel64 --out outputs/pimentel
python -m ppg Pimentel32 Pimentel32Local Pimentel64 Pimentel64Local --out outputs/ar_local
python -m ppg Pimentel32Local Pimentel32LocalHP Pimentel64Local Pimentel64LocalHP --out outputs/ar_hp
python -m unittest discover -s tests -v
```

示例波形持续 96 秒，心率中心值为 75 次/分，呼吸调制频率为 0.25 Hz。运行后打开 `outputs/demo/HR/heart_rate.csv` 看心率，打开 `outputs/demo/SQ/fusion/predictions.csv` 看呼吸率。合成示例的中位数分别为 75 和 15 次/分，详见[实测输出](docs/validation.md)。

## 用自己的记录

BIDMC 文件放在本地 `data/raw/`。预测读取 `bidmc_01_Signals.csv` 中的时间及 PLETH，以及 `bidmc_01_Fix.txt` 中的采样率。只有指定 `--evaluate` 才读 `bidmc_01_Breaths.csv` 做呼吸率评价。编号按需替换。

```bash
python -m ppg HR B R C FC S0 SP SQ --data data/raw --ids 1 2 --evaluate
```

同一批次按记录复用计算。每个实验写入 `outputs/<记录>/<方案>/`，重复运行同一配置会更新同名文件。需要保留不同批次时指定 `--out outputs/run02`。比较以命令中的第一个 RR 方案为基准，时间窗相同时报告共同、新增、丢失窗口。不同窗长或步长分别评价。ECG 参考评价另见[心率接口](docs/experiments.md#心率评价)。

也可以直接传入等间隔、有限值的 125 Hz 波形。

```python
from ppg import Pipeline, SignalRecord
from ppg.data.synthetic import demo

record = SignalRecord("example", demo().values, fs=125)
lab = Pipeline()
baseline = lab.run(record, "B")
weighted = lab.run(record, "SQ")
print(weighted.fusion.to_frame()[["end_s", "rr_brpm", "rejection_reason"]].tail())
print(weighted.trace["stages"]["fft"])  # 与 B 共用 FFT
```

## 如何选入口

| 目的 | 从这里开始 |
|---|---|
| 学习最早的 MSPTD 心率复现 | [HR](ppg/configs/papers/HR.json) · [MSPTD 内层](ppg/beat_detection/msptd_core.py) · [心率计算](ppg/estimation/hr.py) |
| 学习 Karlen 2013 的三路调制 | [B](ppg/configs/papers/B.json) · [调制实现](ppg/extraction/modulation.py) · [Smart Fusion](ppg/fusion/smart_fusion.py) |
| 学习 Pimentel 2017 核心算法 | [Pimentel32](ppg/configs/papers/Pimentel32.json) · [Pimentel64](ppg/configs/papers/Pimentel64.json) · [Burg](ppg/estimation/burg.py) · [SQI](ppg/quality/pimentel.py) · [替代检测器与复现边界](docs/papers.md) |
| 避免截断斜坡被选作呼吸峰 | [Pimentel32Local](ppg/configs/experiments/Pimentel32Local.json) · [Pimentel64Local](ppg/configs/experiments/Pimentel64Local.json) · [同窗验证](docs/validation.md#ar-局部峰实验) |
| 评估带内低频误选 | [32 秒高通](ppg/configs/experiments/Pimentel32LocalHP.json) · [64 秒高通](ppg/configs/experiments/Pimentel64LocalHP.json) · [离线配对实验](docs/experiments.md#调制高通与局部峰) · [39 条验证](docs/validation.md#ar-局部峰与高通) |
| 排查平线、漏搏、多候选峰 | [F、R、C 和组合](ppg/configs/experiments) · [回补逻辑](ppg/beat_detection/recovery.py) |
| 对比频谱权重 | [RQI](ppg/quality/indices.py) · [权重公式](ppg/fusion/weights.py) · [频谱融合](ppg/fusion/spectral.py) |
| 尝试 MSPTD 接呼吸率 | [MSPTD_RR](ppg/configs/experiments/MSPTD_RR.json) 仅作接口实验 |

历史验证使用已有开发记录，没有独立验证集。研究与教学用途。原始数据、论文 PDF、个人课件及逐窗生理结果不随仓库发布。许可与上游出处见 [NOTICE](NOTICE.md) 和 [LICENSE](LICENSE)。
