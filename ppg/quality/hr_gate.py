"""第7课：长平线掩码与论文20秒外层窗口（有限数据路径）。

Adapted from assess_beat_detectors.m, Peter H. Charlton, (c) 2022,
GNU GPL-3.0-or-later, WITHOUT ANY WARRANTY. Original license retained in
upstream assess_beat_detectors.m; see references/UPSTREAM_LICENSE.md.
Commit: c397be7afc0d8a1601a85cd673718372e40f1f59.
不是完整SQI。输入含NaN时明确报错，本课不移植缺失值预处理分支。
"""

import numpy as np


def mask_hr_queries_by_exclusion(query_times, excluded, fs=100, window_s=8):
    """教学发布门控：前8秒任一采样被排除就不发布，避免保持跨越坏段。

    这是明确标注的教学规则，不声称逐行移植论文50Hz质量movmin协议。
    用于现有HR结果的发布/覆盖率演示，不重新估计被排除的心搏。
    """
    q = np.asarray(query_times, dtype=float)
    excluded = np.asarray(excluded, dtype=bool)
    if q.ndim != 1 or excluded.ndim != 1 or not np.isfinite(q).all():
        raise ValueError("查询时间和排除掩码应为一维")
    prefix = np.r_[0, np.cumsum(excluded)]
    allow = np.zeros(len(q), dtype=bool)
    for i, end in enumerate(q):
        left = int(np.ceil((end - window_s) * fs))
        right = int(np.floor(end * fs))
        if left < 0 or right >= len(excluded):
            continue
        allow[i] = prefix[right + 1] - prefix[left] == 0
    return allow
