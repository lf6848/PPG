"""第7课：长平线掩码与论文20秒外层窗口（有限数据路径）。

Adapted from assess_beat_detectors.m, Peter H. Charlton, (c) 2022,
GNU GPL-3.0-or-later, WITHOUT ANY WARRANTY. Original license retained in
upstream assess_beat_detectors.m; see references/UPSTREAM_LICENSE.md.
Commit: c397be7afc0d8a1601a85cd673718372e40f1f59.
不是完整SQI。输入含NaN时明确报错，本课不移植缺失值预处理分支。
"""

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d


def identify_flat_no_signal(signal, fs, threshold_s=0.2):
    """原作者：1秒局部包络上的等值平线，组长严格大于round(fs*0.2)。"""
    x = np.asarray(signal, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("本课长平线函数仅支持长度至少2的有限一维数据")
    if not np.isfinite([fs, threshold_s]).all() or fs < 1 or threshold_s < 0:
        raise ValueError("采样率和阈值不合法")
    envelope_samples = int(np.floor(fs + 0.5))  # MATLAB正数round为半值向上。
    upper = maximum_filter1d(x, size=envelope_samples, mode="nearest", origin=0)
    lower = minimum_filter1d(x, size=envelope_samples, mode="nearest", origin=0)
    on_envelope = (x == upper) | (x == lower)
    boundaries = np.r_[True, np.diff(x) != 0, True]
    boundaries[(~boundaries) & np.r_[False, ~on_envelope]] = True
    # 边界下标的差给出各组包含多少样本；再逐组还原为每个样本的组长。
    lengths = np.diff(np.flatnonzero(boundaries))
    duration_samples = np.repeat(lengths, lengths)
    no_signal = duration_samples > int(np.floor(fs * threshold_s + 0.5))
    return {
        "no_signal": no_signal,
        "duration_samples": duration_samples,
        "upper": upper,
        "lower": lower,
        "on_envelope": on_envelope,
    }


def resample_no_signal_125_to_100(no_signal):
    """按预处理源码previous映射逻辑掩码，不用FIR重采样或任意膨胀。"""
    mask = np.asarray(no_signal, dtype=bool)
    if mask.ndim != 1 or (len(mask) - 1) % 5:
        raise ValueError("本课要求125Hz长度减1为5的倍数，以覆盖相同末端时间")
    raw_times = np.arange(len(mask)) / 125
    intervals = (len(mask) - 1) * 4 // 5
    k = np.arange(intervals // 2 + 1)
    query = np.empty(intervals + 1)
    query[k] = k * 0.01
    query[intervals - k] = raw_times[-1] - k * 0.01
    if intervals % 2 == 0:
        query[intervals // 2] = raw_times[-1] / 2
    selected = np.searchsorted(raw_times, query, side="right") - 1
    if np.any(selected < 0) or np.any(selected >= len(mask)):
        raise ValueError("掩码映射超出原始时间范围")
    return mask[selected]
