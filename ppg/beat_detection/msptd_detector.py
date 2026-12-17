# SPDX-License-Identifier: MIT
# Python adaptation of msptd_beat_detector.m.
# Copyright (c) 2022 Peter H. Charlton; teaching adaptation 2026.
# Source: c397be7afc0d8a1601a85cd673718372e40f1f59
# Full MIT permission and warranty notice is retained in msptd_core.py and
# upstream msptd_beat_detector.m; this module uses the same terms.
"""第4课：原作者MSPTD外层的100Hz、有限数据路径。

输入为第二课已预处理的信号，输出为整条输入中的0起点峰/谷下标。
这里只完成msptd_beat_detector，不包含detect_ppg_beats的峰谷配对和中幅点。
"""

from math import ceil

import numpy as np

from .msptd_core import detect_msptd_core


def make_msptd_windows(length, fs=100.0):
    """逐项保留MATLAB闭区间的点数语义，返回Python半开切片。"""
    if fs != 100.0:
        raise ValueError("当前课程只验证了预处理后的100 Hz路径")
    if length < 3:
        raise ValueError("至少需要3个采样点")
    win_samples = int(6 * fs)
    if length <= win_samples:
        return [(0, length)]

    step = 480  # MATLAB round(6*100*(1-0.2))；当前路径恰为整数。
    # 原MATLAB 1:480:(N-600)；转换到0起点后，右端不包含N-600。
    starts = list(range(0, length - win_samples, step))
    windows = [(s, s + win_samples + 1) for s in starts]
    if windows[-1][1] < length:
        windows.append((length - win_samples - 1, length))
    return windows


def refine_extrema(window, indices, tolerance, kind):
    """在未去趋势的窗口上，对候选附近±tolerance取max或min。"""
    if kind not in ("peak", "trough"):
        raise ValueError("kind须为peak或trough")
    refined = []
    for p in indices:
        left = int(p) - tolerance
        right = int(p) + tolerance + 1  # 包含右端的那个邻居。
        if left < 0 or right > len(window):
            # 原MATLAB在此也无法合法索引；不静默截边以假装全输入等价。
            raise ValueError("候选太靠边，无法按原源码取完整定位区间")
        neighborhood = window[left:right]
        offset = np.argmax(neighborhood) if kind == "peak" else np.argmin(neighborhood)
        refined.append(left + int(offset))
    return np.asarray(refined, dtype=int)


def detect_msptd(signal, fs=100.0):
    """整条记录：分窗→内层→局部定位→全局映射→精确下标去重。"""
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError("只支持一维有限数据；质量筛选与缺失处理另行实现")
    windows = make_msptd_windows(len(signal), fs)
    tolerance = ceil(fs * 0.05)
    all_peaks, all_troughs, traces = [], [], []

    for start, stop in windows:
        window = signal[start:stop]
        core = detect_msptd_core(window)
        local_peaks = refine_extrema(window, core["peaks"], tolerance, "peak")
        local_troughs = refine_extrema(window, core["troughs"], tolerance, "trough")
        global_peaks = start + local_peaks
        global_troughs = start + local_troughs
        all_peaks.append(global_peaks)
        all_troughs.append(global_troughs)
        traces.append(
            {
                "start": start,
                "stop_exclusive": stop,
                "samples": stop - start,
                "lambda_max": core["lambda_max"],
                "lambda_min": core["lambda_min"],
                "core_peaks": core["peaks"].tolist(),
                "core_troughs": core["troughs"].tolist(),
                "refined_peaks": local_peaks.tolist(),
                "refined_troughs": local_troughs.tolist(),
                "global_peaks": global_peaks.tolist(),
                "global_troughs": global_troughs.tolist(),
            }
        )

    before_peaks = np.concatenate(all_peaks)
    before_troughs = np.concatenate(all_troughs)
    # 原函数末尾的unique和tidy_beats都只排序并移除完全相同的下标。
    peaks = np.unique(before_peaks)
    troughs = np.unique(before_troughs)
    return {
        "peaks": peaks,
        "troughs": troughs,
        "all_peaks_before_unique": before_peaks,
        "all_troughs_before_unique": before_troughs,
        "windows": traces,
        "fs": fs,
        "tolerance_samples": tolerance,
    }
