# SPDX-License-Identifier: GPL-3.0-or-later
# IMS portion derived from RRest (Copyright (C) 2016 King's College London),
# adaptPulseSegment.m written by Marco A. Pimentel. See references/ licenses.
import numpy as np


def matlab_prctile(a, q):
    """MATLAB prctile 的中点概率约定；不是 NumPy 默认 linear。"""
    return float(np.quantile(a, q / 100, method="hazen"))


def ims_segments(x, fs=300.0, m=10, diagnostics=False):
    """移植公开 RRest 的 IMS + 自适应幅度阈值；不是 Karlen 私有源码。

    保留源程序的线段缓冲写入顺序，包括其最后缓冲行；MATLAB 实测核对。
    返回配对峰谷及粗线段伪差，全部是 Python 0-based 下标。
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or m < 2:
        raise ValueError("Invalid IMS input")
    nseg = len(x) // m
    if nseg < 3:
        empty = np.empty((0, 2), int)
        return empty, (
            {k: empty.copy() for k in ("rejected", "clipped", "large")}
            if diagnostics
            else empty.copy()
        )
    lines = np.zeros((nseg, 2), int)
    slopes = np.zeros(nseg)
    lines[0] = (0, m - 1)
    slopes[0] = (x[m - 1] - x[0]) / (m - 1)
    z, seg_in_line = 1, 1
    for seg in range(1, nseg):
        lines[z] = (seg * m, (seg + 1) * m - 1)
        a, b = lines[z]
        slopes[z] = (x[b] - x[a]) / (b - a)
        if np.sign(slopes[z]) == np.sign(slopes[z - 1]):
            lines[z - 1] = ((seg - seg_in_line) * m, (seg + 1) * m - 1)
            seg_in_line += 1
        else:
            z += 1
            seg_in_line = 1
    lines = lines[np.sum(lines, axis=1) != 0]
    duration = np.diff(lines, axis=1).ravel()
    theta = x[lines[:, 1]] - x[lines[:, 0]]
    alpha = theta / duration
    use = duration >= 0.03 * fs
    lines, theta, alpha = lines[use], theta[use], alpha[use]
    horiz = np.array([np.median(np.abs(np.diff(x[a : b + 1]))) for a, b in lines])
    horiz[(horiz == 0) & (np.diff(lines, axis=1).ravel() <= 0.2 * fs)] = 0.1
    wind = theta[theta > 0][:10]
    if not len(wind):
        empty = np.empty((0, 2), int)
        return empty, (
            {"rejected": lines.copy(), "clipped": lines.copy(), "large": empty.copy()}
            if diagnostics
            else lines.copy()
        )
    low, high = matlab_prctile(wind, 95) * np.array([0.6, 1.8])
    peaks, artifacts, clipped, large, history = [], [], [], [], []
    flag = 0
    for j in range(len(lines) - 1):
        value = theta[j]
        if not peaks:
            if alpha[j] > 0 and value >= low and value <= high:
                low, high = value * 0.5, value * 2
                peaks.append(lines[j].copy())
                history.append(value)
            continue
        positive = alpha[j] > 0 and alpha[j - 1] != 0 and alpha[j + 1] != 0
        unclipped = value > 0 and (
            (theta[j - 1] != 0 or horiz[j - 1] != 0) and (theta[j + 1] != 0 or horiz[j + 1] != 0)
        )
        if positive or unclipped:
            if low <= value <= high and lines[j, 1] >= peaks[-1][1] + 0.24 * fs:
                low, high = (low + value * 0.6) / 2, value * 2
                flag = 0
                history.append(value)
                peaks.append(lines[j].copy())
            else:
                if value > high:
                    large.append(lines[j].copy())
                if flag > 0:
                    low = (low + min(history[-5:]) * 0.5) / 2
                    high = max(history[-5:]) * 1.6
                flag += 1
                artifacts.append(lines[j].copy())
        elif value == 0 and horiz[j] == 0:
            artifacts.append(lines[j].copy())
            clipped.append(lines[j].copy())
    pairs = np.asarray(peaks, int).reshape(-1, 2)
    # 与公开实现一致，局部极值细化；np.argmax 平局取首点，与 MATLAB max 一致。
    for row in pairs:
        for col, func in ((0, np.argmin), (1, np.argmax)):
            left, right = max(0, row[col] - m), min(len(x) - 1, row[col] + m)
            row[col] = left + func(x[left : right + 1])
    for j in range(1, len(pairs)):
        a, b = pairs[j - 1, 1], pairs[j, 1]
        pairs[j, 0] = a + np.argmin(x[a : b + 1])
    rejected = np.asarray(artifacts, int).reshape(-1, 2)
    if diagnostics:
        return pairs, {
            "rejected": rejected,
            "clipped": np.asarray(clipped, int).reshape(-1, 2),
            "large": np.asarray(large, int).reshape(-1, 2),
        }
    return pairs, rejected
