# 来源、许可与修改记录

本仓库作为整体采用 GNU GPL v3 或后续版本，全文见 [LICENSE](LICENSE)。保留各上游文件的许可、版权与免责说明。数据集与论文分别遵循其来源要求。

- IMS 来自 RRest 公开实现的 Python 移植。原始文件为 Marco A. Pimentel 编写的 `adaptPulseSegment.m`，Copyright (C) 2016 King's College London。见 [RRest 许可](references/RRest_LICENSE.txt)。
- MSPTD 与配套心率流程来自本项目早期 Python 教学复现。参考 [Peter H. Charlton 的 PPG-beats](https://github.com/peterhcharlton/ppg-beats/tree/c397be7afc0d8a1601a85cd673718372e40f1f59)，版本标识见各源文件。MSPTD 核心与检测器保留 MIT 许可，完整声明见 [msptd_core.py](ppg/beat_detection/msptd_core.py)。其余预处理、配对、评价等移植按文件头许可执行。
- ECG 参考涉及 Joachim Behar 等的 jqrs、Gari Clifford 的 rpeakdetect 和 Charlton 的检测与评价流程。jqrs 移植保留 GPL-2.0-or-later。其他声明见 [PPG-beats 许可汇总](references/UPSTREAM_LICENSE.md) 与 [评价模块](ppg/evaluation)。
- 2026-12-17 整理。在上述教学实现基础上拆分模块、调整导入、保留峰谷与中幅点的对应关系，新增共享处理接口、可配置实验、缓存、结果导出与回归工具。源码注释中的课次和 MATLAB 文件名标识历史来源。
- 本仓库不分发原始生理记录、人工标注、论文 PDF 或上游 MATLAB 工程。使用本地 BIDMC 文件可参考[数据集 DOI](https://doi.org/10.13026/C2208R)。
