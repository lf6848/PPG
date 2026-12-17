"""第5课：原作者 detect_ppg_beats.m 的峰谷整理与上升支中幅点。

Adapted from Peter H. Charlton, Copyright (c) 2022, GPL-3.0-or-later.
Upstream commit: c397be7afc0d8a1601a85cd673718372e40f1f59.
This program is free software under GNU GPL version 3 or later, WITHOUT ANY
WARRANTY; see references/UPSTREAM_LICENSE.md and the original source header.

只处理有限的一维波形和合法的0起始整数下标。未加入质量筛选或生理阈值。
"""

import numpy as np


def local_extrema(signal, kind):
    """相邻点局部极值；平台仅取中间点，端点不算极值。

    MATLAB islocalmin/islocalmax 默认 FlatSelection='center'。
    偶数长度平台取偏左的中心点；由本课原生MATLAB平台用例核对。
    """
    x = np.asarray(signal, dtype=float)
    found = np.zeros(len(x), dtype=bool)
    start = 1
    while start < len(x) - 1:
        end = start
        while end + 1 < len(x) and x[end + 1] == x[start]:
            end += 1
        if end < len(x) - 1:
            if kind == "min":
                is_extremum = x[start] < x[start - 1] and x[end] < x[end + 1]
            else:
                is_extremum = x[start] > x[start - 1] and x[end] > x[end + 1]
            if is_extremum:
                found[(start + end) // 2] = True
        start = end + 1
    return found


def remove_unseparated(signal, indices, kind):
    """两峰间须有局部谷，两谷间须有局部峰；否则删较弱者，直到稳定。"""
    opposite = local_extrema(signal, "min" if kind == "peak" else "max")
    indices = indices.copy()
    while True:
        remove = []
        for i in range(len(indices) - 1):
            left, right = indices[i : i + 2]
            if not opposite[left + 1 : right].any():
                heights = signal[indices[i : i + 2]]
                weaker = np.argmin(heights) if kind == "peak" else np.argmax(heights)
                remove.append(i + int(weaker))
        if not remove:
            return indices
        indices = np.delete(indices, np.unique(remove))


def insert_missing(signal, extrema, other_extrema, other_kind):
    """连续同类事件间补另一类极值；搜索前减去端点连线。"""
    all_indices = np.concatenate([other_extrema, extrema])
    is_other = np.concatenate(
        [np.ones(len(other_extrema), dtype=bool), np.zeros(len(extrema), dtype=bool)]
    )
    order = np.argsort(all_indices, kind="stable")
    ordered = all_indices[order]
    flags = is_other[order]
    repeated = np.flatnonzero(flags[:-1] & flags[1:])
    # 保留作者顺序：先确定本轮相邻同类对，再依次修改候选数组。
    for i in repeated:
        left, right = ordered[i : i + 2]
        baseline = np.linspace(signal[left], signal[right], right - left + 1)
        residual = signal[left : right + 1] - baseline
        relative = int(np.argmin(residual) if other_kind == "peak" else np.argmax(residual))
        if relative == 0 or relative == right - left:
            other_extrema = other_extrema[other_extrema != left]
        else:
            extrema = np.sort(np.append(extrema, left + relative))
    return extrema, other_extrema


def tidy_peaks_and_onsets(signal, peaks, onsets):
    """按原作者六条整理规则执行；额外返回各阶段快照，方便学习。"""
    x = np.asarray(signal, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("需要非空、有限的一维预处理PPG")
    arrays = []
    for indices in (peaks, onsets):
        a = np.asarray(indices)
        if a.ndim != 1 or not np.isfinite(a).all() or np.any(a != np.floor(a)):
            raise ValueError("候选下标必须是一维有限整数")
        a = a.astype(np.int64)
        if np.any(a < 0) or np.any(a >= len(x)):
            raise ValueError("候选下标越界")
        arrays.append(a)
    peaks, onsets = arrays
    stages = []

    def snapshot(name):
        stages.append({"name": name, "peaks": peaks.copy(), "onsets": onsets.copy()})

    snapshot("input")
    peaks, onsets = np.unique(peaks), np.unique(onsets)
    shared = np.intersect1d(peaks, onsets)
    peaks, onsets = np.setdiff1d(peaks, shared), np.setdiff1d(onsets, shared)
    snapshot("remove_repeated")
    peaks = remove_unseparated(x, peaks, "peak")
    snapshot("separate_peaks")
    onsets = remove_unseparated(x, onsets, "onset")
    snapshot("separate_onsets")
    onsets, peaks = insert_missing(x, onsets, peaks, "peak")
    snapshot("insert_onsets")
    peaks, onsets = insert_missing(x, peaks, onsets, "onset")
    snapshot("insert_peaks")
    while len(onsets) and len(peaks) and onsets[0] > peaks[0]:
        peaks = peaks[1:]
    while len(peaks) and len(onsets) and peaks[-1] < onsets[-1]:
        onsets = onsets[:-1]
    snapshot("trim_boundaries")
    # 原源码此处仅处理某一类为空，并非任意情况下强行裁成等长。
    if not len(peaks) or not len(onsets):
        peaks, onsets = np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    snapshot("ensure_nonempty_pair")
    return {"peaks": peaks, "onsets": onsets, "stages": stages}


def calc_mid_amp_points(signal, peaks, onsets):
    """每对谷→峰内，取幅值最接近两端平均值的采样点；平局取最早。"""
    x = np.asarray(signal, dtype=float)
    if len(peaks) != len(onsets) or np.any(onsets > peaks):
        raise ValueError("本课中幅点路径要求整理后的等长、谷在峰前的配对")
    mid_amps = np.empty(len(onsets), dtype=np.int64)
    for i, (onset, peak) in enumerate(zip(onsets, peaks)):
        desired_height = (x[onset] + x[peak]) / 2
        relative = int(np.argmin(np.abs(x[onset : peak + 1] - desired_height)))
        mid_amps[i] = onset + relative
    return mid_amps


def postprocess_ppg(signal, peaks, onsets):
    """本课计算入口：输入第4课候选，输出配对峰、谷、中幅点和阶段轨迹。"""
    result = tidy_peaks_and_onsets(signal, peaks, onsets)
    result["mid_amps"] = calc_mid_amp_points(signal, result["peaks"], result["onsets"])
    return result
