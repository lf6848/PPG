"""第6课：逐搏心率、作者8秒窗公式、前值保持和监护数值比较。

Windowed HR and sample-and-hold adapted from assess_beat_detectors.m,
Peter H. Charlton, Copyright (c) 2022, GPL-3.0-or-later.
Upstream commit c397be7afc0d8a1601a85cd673718372e40f1f59.
Free software under GNU GPL version 3 or later; WITHOUT ANY WARRANTY.
See references/UPSTREAM_LICENSE.md and the original source license header.

逐搏心率和监护比较为教学辅助；不代替ECG匹配、质量筛选或论文评价。
"""

import numpy as np


def validate_times(beat_times):
    t = np.asarray(beat_times, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("心搏时刻必须是一维、有限、严格递增的秒数")
    return t


def instantaneous_hr(beat_indices, fs):
    """教学用：相邻同类标志点间期的倒数，时间记在后一搏。"""
    indices = validate_times(beat_indices)
    if (
        not np.isfinite(fs)
        or fs <= 0
        or np.any(indices != np.floor(indices))
        or np.any(indices < 0)
    ):
        raise ValueError("需要合法非负整数下标和正采样率")
    times = indices / fs
    intervals = np.diff(times)
    return {"time": times[1:], "ibi": intervals, "hr": 60 / intervals}


def calc_hr_from_window(beat_times, win_durn=8.0):
    """源码公式：N个点只有N-1个完整间期；win_durn不直接作分母。"""
    t = validate_times(beat_times)
    if len(t) < 2:
        return float("nan")  # 原代码空数组或0/0同样给NaN，显式处理更易读。
    return 60 * (len(t) - 1) / (t[-1] - t[0])


def calc_hrs_from_beat_timings(
    beat_times, beat_quality, signal_start=0.0, signal_end=480.0, win_durn=8.0
):
    """原作者路径：每搏末端的闭区间[t-8,t]，缺完整窗/窗内含坏标志则NaN。"""
    t = validate_times(beat_times)
    quality = np.asarray(beat_quality, dtype=bool)
    if quality.shape != t.shape:
        raise ValueError("质量标记必须与心搏时刻一一对应")
    if (
        not np.isfinite([signal_start, signal_end, win_durn]).all()
        or signal_end < signal_start
        or win_durn <= 0
    ):
        raise ValueError("信号起止时间与窗口长度不合法")
    hr = np.full(len(t), np.nan)
    for i, end in enumerate(t):
        start = end - win_durn
        if start < signal_start or end > signal_end:
            continue
        selected = (t >= start) & (t <= end)
        if not quality[selected].all():
            continue
        hr[i] = calc_hr_from_window(t[selected], win_durn)
    return hr


def generate_hr_signal(beat_times, beat_hrs, signal_start=0.0, signal_end=480.0, grid_fs=50):
    """源码前值保持：先删无效HR；网格在有效首末HR之外保持NaN。

    只承诺本课的1/50Hz网格和百分之一秒对齐的信号边界。
    源码删掉NaN后可能跨过内部缺口保持旧值；不是新的质量补全算法。
    """
    t = validate_times(beat_times)
    hr = np.asarray(beat_hrs, dtype=float)
    if hr.shape != t.shape or np.isinf(hr).any():
        raise ValueError("HR形状必须与时刻一致，仅允许有限数或NaN")
    if (
        grid_fs not in (1, 50)
        or not np.isfinite([signal_start, signal_end]).all()
        or signal_end < signal_start
    ):
        raise ValueError("本课仅支持1或50Hz的合法时间网格")
    if not np.allclose(
        np.array([signal_start, signal_end]) * 100,
        np.round(np.array([signal_start, signal_end]) * 100),
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError("本课信号边界须按百分之一秒对齐")
    steps = (signal_end - signal_start) * grid_fs
    if abs(steps - round(steps)) > 1e-9:
        raise ValueError("本课时间区间须覆盖整数个网格步长")
    n = round(steps)
    # MATLAB colon由两端向中间生成，后半段为end-k*step。
    # 不先round：1 ULP差异也可能改变previous在事件时刻选哪一侧。
    step = 1 / grid_fs
    half = n // 2
    k = np.arange(half + 1)
    grid = np.empty(n + 1)
    grid[k] = signal_start + k * step
    grid[n - k] = signal_end - k * step
    if n % 2 == 0:
        grid[half] = (signal_start + signal_end) / 2
    values = np.full(len(grid), np.nan)
    valid = ~np.isnan(hr)
    t, hr = t[valid], hr[valid]
    if len(t) >= 2:
        in_range = (grid >= t[0]) & (grid <= t[-1])
        # 'right'使网格恰好等于事件时刻时，使用这次更新的新值。
        previous = np.searchsorted(t, grid[in_range], side="right") - 1
        values[in_range] = hr[previous]
    return {"time": np.round(grid * 100) / 100, "hr": values}


def comparison_metrics(estimate, reference):
    """只汇总共同有限且参考>0的点；报告覆盖率，不静默隐藏丢弃数量。"""
    estimate, reference = np.asarray(estimate, dtype=float), np.asarray(reference, dtype=float)
    if estimate.shape != reference.shape or estimate.ndim != 1:
        raise ValueError("比较数组须为形状相同的一维数组")
    valid = np.isfinite(estimate) & np.isfinite(reference) & (reference > 0)
    if not valid.any():
        return {
            "total": len(valid),
            "valid": 0,
            "excluded": len(valid),
            "bias_bpm": None,
            "mae_bpm": None,
            "mape_percent": None,
        }
    errors = estimate[valid] - reference[valid]
    return {
        "total": len(valid),
        "valid": int(valid.sum()),
        "excluded": int((~valid).sum()),
        "bias_bpm": float(np.mean(errors)),
        "mae_bpm": float(np.mean(np.abs(errors))),
        "mape_percent": float(100 * np.mean(np.abs(errors) / reference[valid])),
    }
