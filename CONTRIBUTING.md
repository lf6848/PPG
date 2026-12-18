# 新增与修改算法指南

[首页](README.md) · [模块与算法清单](docs/algorithms.md) · [配置清单](docs/experiments.md) · [历史验证](docs/validation.md)

**先判断这次变化会不会改变已有配置的结果。** 只换参数或组合就新增 JSON。需要新公式时，把实现放进对应模块并分配新名称。修复已有实现时，先用测试记录问题，再核对哪些旧结果会变化。

## 1. 新文件放哪里

| 要做的事 | 文件放置位置 | 需要同时检查的入口 |
|---|---|---|
| 新数据集、读取波形 | [ppg/data/](ppg/data) | 输出 `SignalRecord`。参考标注单独读取，只供评价 |
| 滤波、重采样、平线 | [ppg/preprocessing/](ppg/preprocessing) | `protocols.prepare` 返回 `ProcessedSignal` |
| 新心搏检测器、回补 | [ppg/beat_detection/](ppg/beat_detection) | `detect.detect` 返回 `BeatResult`，同步检查预处理采样率与 `Pipeline.run` 的检测器限制 |
| 新呼吸调制通路 | [ppg/extraction/](ppg/extraction) | `modulation.CHANNELS` 注册名称，`extract` 指定单位，配置的 `channels` 显式选择 |
| 新频率估计器 | [ppg/estimation/](ppg/estimation) | 复用 `core/windowing.py`，返回 `EstimationResult`，在流水线加入选择逻辑 |
| 新质量指标 | [ppg/quality/](ppg/quality) | `indices.py` 计算指标，`assess.py` 记录逐窗结果与适用条件 |
| 新权重或融合算法 | [ppg/fusion/](ppg/fusion) | 只改权重看 `weights.py`。新融合器接入 `MODES` 和 `build_fuser` |
| 新评价指标、参考构造 | [ppg/evaluation/](ppg/evaluation) | 预测结束后接入评价，不能让参考进入检测、估计或权重计算 |
| 共享类型、时间窗、调度、缓存、导出 | [ppg/core/](ppg/core) | [类型](ppg/core/types.py)、[心搏接口](ppg/core/beats.py)、[流水线](ppg/core/pipeline.py) |

Python 文件使用小写下划线命名。算法实现按功能归档，一篇论文或一次实验可以引用多个模块。`ppg/` 顶层仅保留包入口 `__init__.py` 和命令入口 `__main__.py`。若确实要新增一级模块，先说明现有目录为何无法容纳，再同步此表和相关测试。

| 其他内容 | 保存位置 |
|---|---|
| 论文复现的固定参数 | [ppg/configs/papers/](ppg/configs/papers) |
| 自定义组合、消融和参数变体 | [ppg/configs/experiments/](ppg/configs/experiments) |
| 单元测试、独立回归工具 | [tests/](tests) 下的 `test_*.py`、[tools/](tools) |
| 算法说明、论文对应关系、验证摘要 | [docs/](docs) |
| 本地试验配置、原始数据、运行输出 | `tmp/`、`data/raw/`、`outputs/<批次>/`，均在仓库根目录下且已忽略 |

## 2. 只改参数的例子

把 B 的窗长从 32 秒改为 16 秒，保留 B 的原始结果。下列 Python 代码在仓库根目录运行，创建临时配置。文件已存在时会停止，避免覆盖。

```python
from pathlib import Path
import json
from ppg import load_config

cfg = load_config("B")
cfg["id"] = "B_16s"
cfg["parameters"]["window_s"] = 16
path = Path("tmp/B_16s.json")
path.parent.mkdir(exist_ok=True)
with path.open("x", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
```

```bash
python -m ppg B tmp/B_16s.json --out outputs/window_check
```

96 秒示例中，B 生成 65 个窗口，B_16s 生成 81 个。两者起止时间不同，不能直接做同窗比较。可分别带 `--evaluate` 在本地数据上评价。

确定保留后将配置移入 `ppg/configs/experiments/B_16s.json`，此后可运行 `python -m ppg B_16s`。文件名去掉 `.json` 后必须与 `id` 一致。两个预设目录共用名称，大小写也要避免冲突。仅使用英文字母、数字、下划线和连字符。配置直接放在上述目录，继续嵌套会导致预设发现和打包遗漏。

## 3. 新增或修改实现

### 例 A　新增一个 RQI

1. 在 `quality/indices.py` 编写指标计算，定义输入、范围、缺失值及适用通路。若逻辑较长，可在同目录单独建文件。
2. 在 `quality/assess.py` 写入各通路的 `quality` 字典。若只想观察指标，先到此为止，保留原权重。
3. 若要用于加权，在 `fusion/weights.py` 增加新的 `weight` 名称，并检查 `fusion/spectral.py` 构造函数使用的示例指标字典。不要改动 SQ 的 `combined` 公式。
4. 复制 [SQ.json](ppg/configs/experiments/SQ.json)，更换文件名、`id` 和 `weight`。测试权重非负、归一化、零总权重拒报及旧方案输出。
5. 检查 `estimation/quality.csv` 的指标和 `fusion/decisions.json` 的实际权重。对照 S0 与 SQ 的相同窗口，记录误差、覆盖率和退化情况。

### 例 B　替换 FFT 或修改检测器

RR 流水线默认调用 FFT，`estimator: burg` 配合 `fusion: ar_median` 选择 Pimentel 路径，配合 `fusion: ar_local` 选择局部峰实验。新增估计器时，在 `core/pipeline.py` 增加配置校验、默认值、算法选择和对应的阶段缓存键。若后续质量指标依赖 FFT 栅格或扰动重算，也要验证兼容性。AR 幅度谱与 FFT 功率谱使用不同的字段和导出文件。

新检测器沿用 `BeatResult` 的谷峰顺序和中幅点配对。保留处理后采样率、原始时间起点和排除标记。`valid=True` 表示纳入，`excluded=True` 表示排除。检查是否应使用保留基线的振幅波形，以及现有 F、R 规则是否适用。

### 修改已有代码时

- **只重构**　先保存旧输出，再比较心搏位置、时间轴、伪差、NaN 位置、逐窗预测和指标。历史回归容差见[验证说明](docs/validation.md)。
- **修复错误**　先增加能重现错误的测试。说明影响的预设、改变的窗口和原因，保留旧结果供核对。不要通过覆盖历史结果或放宽容差来消除差异。
- **尝试新方法**　用新名称或新参数显式选择。避免直接改变 `core/settings.py` 中的共享默认值。新增参数要进入实际计算阶段的缓存键，并能从导出配置追溯。
- **移动文件**　同步修改相对导入、入口、配置发现路径、打包设置、文档链接与测试。检查旧命令能否继续运行。

## 4. 提交前检查

```bash
python -m unittest discover -s tests -v
python -m ppg HR B C S0 SQ --out outputs/smoke_check
git status --short
git diff --check
git diff --cached --check
```

- [ ] 新算法在所属模块中，有正常输入、缺失或平线、边界条件测试。增加不同窗长的预设时，单独验证其预期窗数。
- [ ] [结构测试](tests/test_layout.py) 核对包入口、现有模块目录、预设位置、名称冲突与 ID。[流水线测试](tests/test_pipeline.py) 运行全部内置预设，保护初版配置。自动检查无法判断新公式的科学意义或目录归属是否合理。
- [ ] 修改共享实现时，按[历史验证说明](docs/validation.md)运行受影响的本地回归。记录本次实际验证范围与未验证项。
- [ ] 更新[算法清单](docs/algorithms.md)和[配置清单](docs/experiments.md)。引入参考实现时，在 [NOTICE](NOTICE.md) 与[论文说明](docs/papers.md)补充来源、许可和复现边界。
- [ ] 提交清单中没有原始波形、逐窗结果、论文 PDF、个人路径或临时文件。

**新增算法记录模板**

```text
算法名称与所属模块
代码路径与调用入口
输入输出、采样率、时间单位、掩码含义
配置 ID、默认参数与比较基准
与既有方法的差异和兼容范围
测试命令、数据范围、结果及未验证项
参考来源和许可
```
