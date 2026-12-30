# 模块与算法清单

[返回首页](../README.md) · [配置表](experiments.md) · [验证结果](validation.md)

下表列出已经接入的算法。心率和呼吸率共用心搏接口，各自沿用原复现的时间网格。代码中下标从 0 起算，时间单位为秒，心率用 bpm，呼吸率用 brpm。

| 模块 | 已有算法或功能 | 主要输出与代码 |
|---|---|---|
| Data 数据接入 | BIDMC PPG 与双人呼吸标注分开读取，合成调制波形 | [bidmc.py](../ppg/data/bidmc.py) · [synthetic.py](../ppg/data/synthetic.py) |
| Preprocessing 预处理 | IMS 的 125→300 Hz 多相重采样、F 原始平线保护，MSPTD 的 125→100 Hz 重采样、Kaiser FIR 双向滤波和慢基线去除 | [两套处理协议](../ppg/preprocessing/protocols.py) · [滤波](../ppg/preprocessing/preprocess_ppg.py) |
| 调制信号预处理 | 对 4 Hz 等间隔调制序列做可选的离线双向高通 | [高通](../ppg/preprocessing/highpass.py) |
| Beat Detection 心搏检测 | IMS 线段合并与自适应幅度阈值、R 回补、MSPTD 多尺度峰谷、峰谷整理和上升支中幅点 | [IMS](../ppg/beat_detection/ims.py) · [R](../ppg/beat_detection/recovery.py) · [MSPTD](../ppg/beat_detection/msptd_detector.py) · [配对](../ppg/beat_detection/ppg_fiducials.py) |
| Extraction 呼吸提取 | RIAV、RIIV、RIFV，线性插值、Berger 周期重建 | [调制](../ppg/extraction/modulation.py) · [Berger](../ppg/extraction/berger.py) |
| Estimation 频率估计 | 逐搏 HR、8 秒窗 HR、前值保持，FFT 单峰、候选峰与完整功率谱，Burg 多阶幅度谱 | [HR](../ppg/estimation/ppg_heart_rate.py) · [FFT](../ppg/estimation/fft.py) · [Burg](../ppg/estimation/burg.py) |
| Quality 质量 | 信号平线、外窗排除、逐搏纳入、HR 查询门控、六项呼吸质量指标、双检测器 SQI | [HR 门控](../ppg/quality/hr_gate.py) · [逐窗 RQI](../ppg/quality/assess.py) · [SQI](../ppg/quality/pimentel.py) |
| Fusion 融合 | 算术均值、Smart Fusion、多候选一致性、等权与 RQI 加权频谱、多阶幅度中位谱 | [融合器目录](../ppg/fusion) · [权重](../ppg/fusion/weights.py) · [中位谱](../ppg/fusion/ar_median.py) |
| Evaluation 评价 | 双标注一致性、MAE、RMSE、偏差、两种覆盖率、配对窗口分析，双 ECG 参考、时延、F1、HR 误差 | [RR](../ppg/evaluation/respiration.py) · [配对](../ppg/evaluation/comparison.py) · [ECG](../ppg/evaluation/heart.py) |

[core](../ppg/core) 负责数据契约、窗口、配置、缓存和结果导出。[Pipeline.run](../ppg/core/pipeline.py) 串联各模块。预测函数只接触 PPG 与算法配置。

## 心搏接口和两套质量协议

`SignalRecord` 保存原始波形、记录标识、采样率和时间起点。`ProcessedSignal.values` 用于检测，`amplitudes` 用于读振幅，`valid=True` 表示预处理阶段可用。`BeatResult.pairs` 每行是一个谷和随后的峰，`midpoints` 是上升支中幅点。使用 `peak_times` 和 `trough_times` 可取得含记录起点的秒数。`excluded=True` 表示排除，`valid` 在逐搏层按中幅点取样。平线与排除属于布尔标记，未训练连续 SQI 或 BQI 评分器。

### MSPTD 心率

1. 在原始 125 Hz 波形识别包络平线，按前值映射到 100 Hz。检测波形先去高频和慢基线。
2. 外层为 20 秒闭区间、重叠 5 秒，出现无信号点时跳过整窗。内层 MSPTD 使用 6 秒窗和 20% 重叠，按多尺度局部极值筛选峰谷并细化位置。
3. 整理峰谷，在每个上升支寻找最接近两端振幅均值的采样点。按中幅点排序、去重时同步保留每一对谷峰。
4. 最近 8 秒内若有 N 个合格中幅点，HR 为 `60 × (N−1) / (末时刻−首时刻)`。缺完整窗、少于两搏或包含坏搏时返回 NaN。输出同时保留前值保持与额外教学门控后的心率，后者要求查询窗内没有排除点。

### IMS 平线与回补

- **F** 在重采样前找严格等值段，首末样本相距至少 0.2 秒，向两侧保护 0.08 秒。趋势再向两侧屏蔽 2.65 秒。IMS 的大幅段、削顶及异常间期也进入窗口伪差判定。
- **R** 检查已接受峰之间的长间期。最近最多 8 个历史间期中至少需要 3 个合格值。间隙为局部中位数的 1.6–2.4 倍时，只从 IMS 已拒绝的线段中寻找真实峰。
- 分割后两侧间期各为中位数的 0.65–1.35 倍，且至少 0.24 秒。振幅比、上升时长、单调程度和保护区继续筛选。候选得分过近时保留歧义日志并放弃。接受后重建邻接谷点。参数见 [settings.py](../ppg/core/settings.py)。

## FFT 路径的呼吸调制与估计

| 通路 | 逐搏观测 | 4 Hz 波形 |
|---|---|---|
| RIAV | 峰值减配对前谷值 | 以峰时刻线性插值 |
| RIIV | 峰值强度 | 以峰时刻线性插值 |
| RIFV | 相邻峰的间期 | Berger 在半宽 0.25 秒的局部窗内累计搏相位，求速率的倒数，单位秒 |

端点不外推。默认每 1 秒移动一个 32 秒半开窗，128 点去均值并加 Hamming 窗，保存实 FFT 的完整功率谱。带内搜索范围 0.067–1.08 Hz。常数或含缺失的窗标为不可估。C 在完整谱上找局部峰，再按频带、突出度和间距筛选，每路至多保留 3 峰。

## Pimentel 2017 多阶 AR

1. [三路调制](../ppg/extraction/modulation.py)共用 IMS 的谷峰配对。RIIV 取峰高，RIAV 取峰减前谷，RIFV 取相邻峰间期（秒）并记在左峰。整条记录先按 0.25 秒间距线性插值，端点不外推。三路分别在每个半开窗内减均值、除总体标准差。32 秒窗含 128 点，64 秒窗含 256 点。缺样或近零方差会触发 `missing_or_constant_modulation`。
2. [SQI](../ppg/quality/pimentel.py) 在原始 PPG 上计算非平线比例 K。两组峰按时间递增一对一匹配，绝对时差 ≤ 150 ms，匹配数 m。两组计数分别为 n1、n2，F1 = 2m/(n1+n2)，两组均空时取零。SQI = F1 × K，低于 0.9 标为 `low_sqi`，不拟合 AR。SQI 衡量脉搏可检测性，可能放行呼吸调制很弱的窗口。
3. [Burg 递推](../ppg/estimation/burg.py)从前后向残差求反射系数，保留每路 2–19 阶的分母系数。对每个模型计算 `|H(f)| = 1 / |1 − Σ a_k exp(−j 2π f k / 4)|`。代码用实 FFT 在等距频率上求分母多项式的值。输入是模型系数，未给波形加窗，也未乘创新方差或将幅度平方。
4. [ar_median](../ppg/fusion/ar_median.py) 在每个频点对 3 × 18 个幅度一起排序，取第 27 和第 28 项的均值。4–65 brpm 闭区间内最大值对应最终 RR，平局取低频。逐路 RR 只作诊断。没有额外的三路 SD 门槛，也不使用 S 系列权重。

### 局部峰实验

`ar_local` 仅改变第 4 步的选峰规则。用同一组分母系数补算 3.9 与 65.1 brpm 两格的中位幅度，供 4 和 65 brpm 的端点判断使用。对扩展谱调用 SciPy `find_peaks`，选带内幅度最高的局部峰。等高取低频，平顶取中点并向下取整。真正的端点峰可入选，单调斜坡无法入选。没有候选时以 `no_local_peak` 拒报。逐路诊断仍沿用原来的带内最大值。

### 调制高通实验

`LocalHP` 保留局部峰选取，改变 [Burg 拟合](../ppg/estimation/burg.py)前的输入。三路插值到 4 Hz 后，对每路连续有限区间分别做二阶 Butterworth 高通，单向设计截止频率为 4/60 Hz。使用 SOS 前后向滤波，奇对称延拓 9 点，截止点的双向稳态幅度约为输入的一半。保留 NaN 和长度不超过 9 点的短段，较长的纯常量段置零，避免放大浮点残差。过滤后再分窗、标准化，重新拟合全部模型。

原始 PPG、两组峰、SQI、窗长、搜索范围和判峰规则保持不变。插值结果与 SQI 可复用，高通阶段单独缓存，截止频率变化会重新计算后续 AR 和融合。双向滤波使用窗外及未来样本，只适用于离线分析。靠近截止频率的真实慢呼吸也会衰减。

## 六项呼吸质量指标

| 配置 | 指标 | 计算含义 |
|---|---|---|
| SP | 谱峰突出度 P | 带内最高峰在完整谱的突出度除以峰高 |
| SE | 能量集中度 E | 主峰与左右各一格的带内能量占比 |
| SA | 自相关周期性 A | 呼吸周期对应滞后范围内的最大归一化自相关，截到 0–1 |
| SI | 间期质量 I | 1 减重叠异常间期比例，结合 0.23–2.4 秒及过去间期比值 |
| ST | 时间稳定性 T | 与最近 5 步合格估计的中位数比较，绝对偏差按 3.75 brpm 指数衰减 |
| SJ | 峰位扰动稳定性 J | 对峰时刻施加 8 轮 ±1/300 秒扰动，重建 RIFV，按平均频移相对 FFT 栅格指数衰减 |

I、J 仅作用于 RIFV，其他通路取中性因子 1。SQ 采用 `(P × E × A)^(1/3) × I`，T 和 J 仅做单项实验。固定随机种子为 20261211。以上均为本项目工程定义。

## 如何融合与拒报

- `mean` 对有效单值求均值，任一路缺失或窗口存在伪差时拒报。单通路可用它直接输出。
- `smart` 还要求各通路样本标准差不超过 4 brpm。
- `candidates` 枚举候选组合，先应用相同 SD 门槛，再结合候选对数置信度与通路离散度评分。
- `spectral` 先按各路带内总功率归一化，再按等权或质量权重加权，取融合谱最大值。任一路谱无效、权重和为零或存在伪差时拒报。融合峰邻域占比记录为置信度，未作概率校准。

频谱权重由融合器解释。RQI 阶段只计算指标。比较方案时同时检查输出覆盖率与同窗误差。
