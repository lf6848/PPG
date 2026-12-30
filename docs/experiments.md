# 实验配置与扩展方法

[首页](../README.md) · [算法清单](algorithms.md) · [验证结果](validation.md)

## 内置配置

[论文路径](../ppg/configs/papers) 存放 HR、B 和两套 Pimentel 配置。[实验目录](../ppg/configs/experiments) 放已有改进和跨路径组合。预设名与 JSON 文件名一致。

| ID | 预处理与检测 | 估计与融合 |
|---|---|---|
| HR | MSPTD，课程质量协议 | 中幅点，8 秒 HR，1 Hz 查询 |
| B | IMS | 三路 FFT 最高峰，Smart Fusion |
| Pimentel32 | IMS 提取，MSPTD 辅助 SQI，三路线性插值 | 32 秒窗，3 秒步长，Burg 2–19 阶幅度中位谱 |
| Pimentel64 | 同 Pimentel32 | 64 秒窗，6 秒步长，其余相同 |
| Pimentel32Local、Pimentel64Local | 与对应窗长的 Pimentel 预设一致 | `ar_local`，对中位谱检测局部峰 |
| Pimentel32LocalHP、Pimentel64LocalHP | 插值后、分窗前对三路做二阶双向高通 | 与 Local 使用相同的 SQI、Burg 和局部峰规则 |
| F | IMS + 原始平线保护 | 同 B |
| R | IMS + 拒绝候选回补 | 同 B |
| FR | IMS + F + R | 同 B |
| C | IMS | FFT 多候选一致性 |
| FC | IMS + F | 同 C |
| RC | IMS + R | 同 C |
| FRC | IMS + F + R | 同 C |
| S0 | IMS | 归一化谱等权 |
| SP | IMS | 谱峰突出度加权 |
| SE | IMS | 频谱能量集中度加权 |
| SA | IMS | 自相关周期性加权 |
| SI | IMS | 间期质量加权 |
| ST | IMS | 频率时间稳定性加权 |
| SJ | IMS | 峰位扰动稳定性加权 |
| SQ | IMS | 复合 RQI 加权 |
| MSPTD_RR | MSPTD，课程质量协议 | 三路 FFT 最高峰，Smart Fusion，实验性 |

S 系列均沿用 B 的 IMS 心搏，完整功率谱与六项质量分数可在同批次复用。MSPTD_RR 用滤波波形检测，在保留基线的 100 Hz 重采样波形读取峰谷幅值，将外窗排除区间传给提取层。这个实验同时改变了采样率和质量协议，不能把差值全归因于检测器。

## 运行 Pimentel 2017

```bash
python -m ppg Pimentel32 Pimentel64 --out outputs/pimentel
python -m ppg Pimentel32 Pimentel64 --data data/raw --ids 1 2 7 13 15 19 20 21 25 32 39 41 --evaluate --out outputs/pimentel_bidmc
```

[32 秒](../ppg/configs/papers/Pimentel32.json)和[64 秒](../ppg/configs/papers/Pimentel64.json)均选择 `estimator="burg"` 与 `fusion="ar_median"`。两者必须配对，使用 IMS、全部三路和独立的 `sqi` 参数，不开启 F/R、`weight` 或 `rqi`。省略估计器时默认 FFT。构造同窗对照可复制 B，按对应窗长、步长修改 `parameters` 并更换 ID。B 同时改变 RIFV、估计、门控和融合，只能作整条路径对照。若首个 RR 配置与后续配置时间窗不同，`metrics.json` 写入 `comparison_skipped`，保留各自的评价。

将上述配置的 `fusion` 换为 `ar_local` 即为局部峰实验。按窗长分两批执行，下列命令可获得同窗比较。输出 `fusion/decisions.json` 在拟合窗中保留原最大值频率 `band_max_brpm` 和按峰高降序排列的 `local_peaks_brpm`。实际结果读取 `fusion/predictions.csv` 的 `rr_brpm`。

```bash
python -m ppg Pimentel32 Pimentel32Local --data data/raw --ids 1 2 7 13 15 19 20 21 25 32 39 41 --evaluate --out outputs/ar_local
python -m ppg Pimentel64 Pimentel64Local --data data/raw --ids 1 2 7 13 15 19 20 21 25 32 39 41 --evaluate --out outputs/ar_local
```

从原预设的一次运行中取出首个成功拟合的窗口，查看 54 张幅度谱及其融合峰。

```python
from ppg import run_pipeline
from ppg.data.synthetic import demo

r = run_pipeline(demo(), "Pimentel32")
w = next(w for w in r.estimation.windows if w.ar is not None)
print(w.start_s, w.end_s, w.sqi)
print(r.estimation.channels, w.ar.orders, w.ar.amplitude.shape)
print(60 * w.ar.frequencies_hz[w.ar.median_amplitude.argmax()])
```

## 调制高通与局部峰

对比 [32 秒](../ppg/configs/experiments/Pimentel32LocalHP.json)和 [64 秒](../ppg/configs/experiments/Pimentel64LocalHP.json)时，分窗长运行，组间使用不同输出目录。下例假定本地已有 01、02 两条完整记录。

```bash
python -m ppg Pimentel32Local Pimentel32LocalHP --data data/raw --ids 1 2 --evaluate --out outputs/ar_hp
python -m ppg Pimentel64Local Pimentel64LocalHP --data data/raw --ids 1 2 --evaluate --out outputs/ar_hp
python -m tools.compare_ar_highpass outputs/ar_hp
```

仅 Burg 路径支持顶层字段 `modulation_highpass_hz`，必须为大于 0、小于 2 的数字，省略时关闭。上述实验固定为 4/60 Hz，不改变频带上下限。高通版的 `extraction/unfiltered.csv` 按时间列出三路插值值，`extraction/signals.csv` 保存实际送入分窗的高通结果，`run.json` 包含滤波参数。

[配对工具](../tools/compare_ar_highpass.py)检查配置、记录与参考摘要、时间轴及参考值。在同批次目录写出逐记录 `paired_summary.csv` 和分窗长 `summary.csv`。只运行一个窗长时追加 `--windows 32` 或 `--windows 64`。按批次建空目录以免混入旧记录。

- `all` 使用全部完整窗，`warm` 要求窗末达到记录起点后 64 秒。输出率和可评覆盖率均以相应协议的总窗数为分母。
- `local_low_error`、`hp_low_error` 在共同可评窗内计数，要求参考 ≥ 10、预测 < 10 且低估 > 5 次/分。`interior_error` 还要求预测 > 4 次/分。阈值仅用于评价。
- `persistent` 和 `introduced` 分别为仍误选、新增误选。`corrected_2` 与 `still_over_5` 分别为原误选中高通后绝对误差 ≤ 2 和 > 5 的窗数，`shifted_over_5` 单列退出误选条件但仍错 > 5 的窗数。详见[验证结果](validation.md#ar-局部峰与高通)。

## 增加实验

临时实验可以从外部路径读取。准备长期保留时，按[新增与修改算法指南](../CONTRIBUTING.md)选择目录、核对 ID 并执行测试。

复制一份配置并换 ID。例如将下列内容存为 `riiv_only.json`，运行 `python -m ppg B riiv_only.json` 即可比较单路和三路。

```json
{
  "id": "RIIV_only",
  "task": "rr",
  "detector": "ims",
  "flat": false,
  "recovery": false,
  "channels": ["RIIV"],
  "parameters": {"window_s": 32, "step_s": 1, "lower_hz": 0.067, "upper_hz": 1.08},
  "fusion": "mean"
}
```

- RR 的 `parameters` 可覆盖 [默认设置](../ppg/core/settings.py)。采样网格按复现协议固定。`smart` 和 `candidates` 至少需要两个通路。`mean` 支持单路。`spectral` 接受 `weight`，可选 `rqi` 参数见 [SpectralQuality](../ppg/quality/assess.py)。
- MSPTD 自带外窗排除，关闭 IMS 专用的 `flat` 和 `recovery`。HR 需要足够长的整秒记录，演示使用 96 秒，原课件使用 480 秒。HR 可指定 `grid_fs` 为 1 或 50。
- 增加调制通路时实现 `(beats, times, grid, fs) → ndarray`，在 [CHANNELS](../ppg/extraction/modulation.py) 登记并指定单位。替换估计器时返回 [EstimationResult](../ppg/core/types.py)，保持窗口、通路和频率单位一致。新的权重公式单独放在 [weights.py](../ppg/fusion/weights.py)。
- 直接从原始波形提取呼吸信号时，可自行构造 `ExtractionResult` 调用 `ppg.estimation.fft.estimate`，绕过心搏检测。当前 CLI 预设只包含逐搏通路。VMD 和 OSA 事件检测尚未接入。

## 中间结果

| 文件 | 用途 |
|---|---|
| `config.json`、`run.json` | 配置、处理参数、记录与代码摘要、各阶段耗时和缓存命中 |
| `wave.npz`、`beats.csv` | 处理波形、幅值、时间轴、有效和排除标记、峰谷与中幅点 |
| `protocol.json`、`heart_rate.csv` | MSPTD 外窗轨迹，HR 保持值、门控标记、发布值 |
| `extraction/` | 连续三路调制、伪差区间、心搏配对及适用时的回补日志 |
| `estimation/` | 逐窗频率、候选、完整 FFT 谱，S 系列含 RQI 和扰动记录 |
| `estimation/sqi.csv`、`sqi_inputs.npz` | Pimentel 逐窗两组峰数、匹配数、F1、平线点数、K、SQI 与是否通过。NPZ 中有两组峰时刻、原始时间轴与滞回平线掩码 |
| `estimation/ar.npz` | 用 `end_s` 对齐成功窗，按窗、通路、阶数、系数保存分母（右补零），另存频率 Hz 和融合幅度谱。无成功窗时仅含空 `end_s` |
| `fusion/` | 逐窗结果、拒绝原因、候选选择或频谱权重与置信度 |
| `evaluation.csv`、`metrics.json` | 指定 RR 评价时生成，含参考及相对基准的同窗、新增和丢失统计 |

`Pipeline` 在进程内缓存最近一条记录。记录内容、标识、采样率、起点、元数据、代码和依赖版本参与标识，各阶段再纳入配置。切换记录会清空缓存。导出文件用于复查，进程重启时重新计算。请将共享数组视作只读。

## 心率评价

以下调用用于 480 秒、125 Hz、同步 II 导联的本地 BIDMC 记录。预测结束后再构造自动 ECG 参考。`paper_quality` 和 `variable_lag` 各可取真或假，对应课件的四种组合。

```python
import pandas as pd
from ppg import run_pipeline
from ppg.data.bidmc import load_bidmc_ppg
from ppg.evaluation.heart import evaluate_ecg

record = load_bidmc_ppg("data/raw", 1)
prediction = run_pipeline(record, "HR")
ecg = pd.read_csv("data/raw/bidmc_01_Signals.csv", skipinitialspace=True)["II"].to_numpy()
result = evaluate_ecg(prediction.beats, ecg, paper_quality=False, variable_lag=False)
print(result["metrics"])
```

ECG 对照独立执行原课件的共同纳入和 50 Hz 评价流程。与 `heart_rate.csv` 的教学门控分开解释。自动参考仍可能含检测、质量和配准误差。
