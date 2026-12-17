"""第十课计算模块：候选事件时延搜索、ECG事件与排除掩码平移。

Adapted from align_ppg_ecg_beats.m, Copyright (c) 2022 Peter H. Charlton.
SPDX-License-Identifier: GPL-3.0-or-later
Fixed commit c397be7afc0d8a1601a85cd673718372e40f1f59.
Finite 100Hz PPG / 125Hz ECG only; nonempty sorted unique integer candidates,
at least 2 ECG beats. No final inclusion/F1/HR assessment here.
"""

import numpy as np


def matlab_round(x):
    """MATLAB实数round：半整数远离0，不使用NumPy的ties-to-even。"""
    values = np.asarray(x, dtype=float)
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def lag_grid(max_lag=10.0, lag_step=0.02):
    """当前课程只验证对称、包含0及两端的等距网格；保留未round原始浮点。"""
    if not np.isfinite([max_lag, lag_step]).all() or max_lag <= 0 or lag_step <= 0:
        raise ValueError("时延范围/步长须有限正数")
    half = round(max_lag / lag_step)
    if half < 1 or not np.isclose(half * lag_step, max_lag, rtol=0, atol=1e-12):
        raise ValueError("本课只支持max_lag为步长整数倍的对称网格")
    grid = np.empty(2 * half + 1)
    k = np.arange(half + 1)
    grid[: half + 1] = -max_lag + k * lag_step
    grid[half:] = max_lag - k[::-1] * lag_step
    grid[half] = 0.0
    return grid


def _indices(x):
    values = np.asarray(x)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values != np.floor(values)):
        raise ValueError("需要一维有限整数下标")
    values = values.astype(int)
    if np.any(values < 0) or np.any(np.diff(values) <= 0):
        raise ValueError("需要非负严格递增下标")
    return values


def select_lag(scores, grid, ecg_fs=125):
    """先最大匹配数，再最小绝对时延；仍平局取网格最先项（负值在前）。"""
    winners = np.flatnonzero(scores == np.max(scores))
    chosen = int(winners[np.argmin(np.abs(grid[winners]))])
    return chosen, int(matlab_round(grid[chosen] * ecg_fs))


def shift_ecg_exclusion(excluded, ecg_indices, lag_samples, variable):
    """ECG排除掩码随事件移动；True=排除，空出来的位置填True。

    标量时延直接搬移；可变路径先在事件间线性插值样本位移再round，
    按旧样本向新下标散射，碰撞保留最后一次写入；参考首末事件外不外推。
    返回掩码和每个旧样本的新下标，便于观察孔洞、边界与碰撞。
    """
    mask = np.asarray(excluded, dtype=bool)
    if mask.ndim != 1:
        raise ValueError("排除掩码须一维")
    n = len(mask)
    shifts = np.asarray(lag_samples, dtype=int).reshape(-1)
    old = np.arange(n)
    if np.all(shifts == 0):
        return mask.copy(), old.astype(float)
    if not variable or len(shifts) == 1:
        shift = int(shifts[0])
        if abs(shift) > n:
            raise ValueError("标量位移超过掩码长度，原函数拼接语义未验证")
        mapped = (old + shift).astype(float)
    else:
        interpolated = np.interp(old, ecg_indices, shifts, left=np.nan, right=np.nan)
        mapped = old + matlab_round(interpolated)
    mapped[mapped < 0] = np.nan
    valid = np.isfinite(mapped) & (mapped < n)
    aligned = np.ones(n, dtype=bool)
    # 显式按原顺序赋值，避免重复目标索引的批量赋值顺序依赖。
    for src in np.flatnonzero(valid):
        aligned[int(mapped[src])] = mask[src]
    return aligned, mapped


def align_ppg_ecg(
    ppg_indices,
    ecg_indices,
    ecg_excluded,
    *,
    ppg_fs=100,
    ecg_fs=125,
    max_lag=10.0,
    lag_step=0.02,
    tolerance=0.15,
    do_windows=True,
    variable_lag=True,
):
    """输入0起始PPG中幅点/ECG参考及ECG排除掩码；输出对齐参考与搜索轨迹。

    ECG正位移=向后移动到PPG时间轴。搜索使用原始候选，不提前按质量筛选；
    60秒计算窗按原顺序覆盖写入最近距离；可变时延组长名为300但单位是心搏数。
    原码1:300:(N-300)且最后组延长至末搏，N=730为前300/后430，而非300/300/130。
    容许窗严格<0.15s；搜索分数使用未量化秒位移，最终位移才round到125Hz样本。
    """
    ppg, ecg = _indices(ppg_indices), _indices(ecg_indices)
    excluded = np.asarray(ecg_excluded, dtype=bool)
    if ppg_fs != 100 or ecg_fs != 125 or not len(ppg) or len(ecg) < 2:
        raise ValueError("本课需非空100Hz PPG和至少两搏125Hz ECG；空分支不生成时延")
    if (
        excluded.ndim != 1
        or ecg[-1] >= len(excluded)
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("掩码范围或容许窗不合法")
    pt, et = ppg / ppg_fs, ecg / ecg_fs
    differences = pt[:, None] - et[None, :]
    grid = lag_grid(max_lag, lag_step)
    # 60秒窗仅组织距离计算，不代表各窗独立估计一个时延。
    if do_windows:
        starts = np.r_[np.arange(int(np.floor(et[-1] / 60)) + 1) * 60.0, et[-1] - 60.0]
        windows = []
        for start in starts:
            pi = np.flatnonzero((pt >= start - max_lag) & (pt <= start + 60 + max_lag))
            ei = np.flatnonzero((et >= start) & (et <= start + 60))
            windows.append((pi, ei))
    else:
        starts = np.empty(0)
        windows = [(np.arange(len(ppg)), np.arange(len(ecg)))]
    if variable_lag:
        block_starts = np.arange(0, len(ecg) - 300, 300, dtype=int)
        if not len(block_starts):
            block_starts = np.array([0])
        block_stops = block_starts + 300
        block_stops[-1] = len(ecg)
    else:
        block_starts = np.array([0])
        block_stops = np.array([len(ecg)])
    scores = np.zeros((len(grid), len(block_starts)), dtype=int)
    distances = np.full((len(ecg), len(grid)), np.nan)
    for col, lag in enumerate(grid):
        for pi, ei in windows:
            if len(pi) and len(ei):
                distances[ei, col] = np.min(np.abs(differences[np.ix_(pi, ei)] - lag), axis=0)
        correct = distances[:, col] < tolerance
        for block, (start, stop) in enumerate(zip(block_starts, block_stops)):
            scores[col, block] = np.count_nonzero(correct[start:stop])
    chosen, block_shifts = [], []
    lags = np.zeros(len(ecg), dtype=int)
    for block, (start, stop) in enumerate(zip(block_starts, block_stops)):
        selected, shift = select_lag(scores[:, block], grid, ecg_fs)
        chosen.append(selected)
        block_shifts.append(shift)
        lags[start:stop] = shift
    aligned_mask, mapped = shift_ecg_exclusion(
        excluded, ecg, lags if variable_lag else [block_shifts[0]], variable_lag
    )
    shifted = ecg + lags
    retained = shifted >= 0  # MATLAB先删除<=0的一起始下标；输出>记录末端的事件保留至下课范围筛选。
    filtered = shifted[retained]
    nonmonotonic = np.zeros(len(filtered), dtype=bool)
    if variable_lag and len(lags) > 1 and not np.all(lags == 0):
        current = -1
        for i, index in enumerate(filtered):
            if index > current:
                current = index
            else:
                nonmonotonic[i] = True
        removed = filtered[nonmonotonic]
        if np.any(removed >= len(aligned_mask)):
            raise ValueError("原源码非单调事件越界扩展掩码未在本课支持")
        aligned_mask[removed] = True
        retained[np.flatnonzero(retained)[nonmonotonic]] = False
    return {
        "aligned_ecg_indices": shifted[retained],
        "aligned_excluded": aligned_mask,
        "lag_samples_per_beat": lags,
        "retained_input_beats": retained,
        "grid_lags_s": grid,
        "scores": scores,
        "search_distances_s": distances,
        "selected_grid_indices": np.asarray(chosen),
        "block_lag_samples": np.asarray(block_shifts),
        "block_starts": block_starts,
        "block_stops_exclusive": block_stops,
        "distance_window_starts_s": starts,
        "sample_destinations": mapped,
        "variable_lag": variable_lag,
    }
