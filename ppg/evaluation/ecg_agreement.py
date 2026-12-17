"""第九课：双ECG一致性与两个明确区分的质量规则。

SPDX-License-Identifier: GPL-3.0-or-later
Agreement and adjacent-quality adapted from detect_ecg_beats.m,
Copyright (c) 2022 Peter H. Charlton; fixed commit c397be7afc0d8a1601a85cd673718372e40f1f59.
Paper-window policy below is an explicit conservative reconstruction from §2.3,
NOT a claim of 2022 archival code equivalence.
"""

import numpy as np


def _indices(values, samples):
    raw = np.asarray(values)
    if raw.ndim != 1 or not np.isfinite(raw).all() or np.any(raw != np.floor(raw)):
        raise ValueError("候选须为一维有限整数下标")
    x = raw.astype(int)
    if np.any(x < 0) or np.any(x >= samples) or np.any(np.diff(x) <= 0):
        raise ValueError("候选须严格递增且位于记录范围")
    return x


def nearest_sample_distance(query, reference):
    """每个query到reference的最近采样距离；无reference时返回inf。"""
    if not len(reference):
        return np.full(len(query), np.inf)
    positions = np.searchsorted(reference, query)
    left = reference[np.clip(positions - 1, 0, len(reference) - 1)]
    right = reference[np.clip(positions, 0, len(reference) - 1)]
    return np.minimum(np.abs(query - left), np.abs(query - right)).astype(float)


def ecg_agreement(first, second, n_samples, fs=125, no_signal=None):
    """输入jqrs/rpeak全局下标，输出第二检测器一致候选与当前源码quality。

    距离严格<.15fs，一致位置取second，不平均、不做一对一匹配。
    相邻搏quality按原源码“合格搏邻域的并集”生成，不等于20秒整窗排除。
    空候选明确返回全False（不复刻上游一侧空数组的尺寸错误）。
    """
    if n_samples <= 0 or fs != 125:
        raise ValueError("本课限定正样本数、125Hz")
    a, b = _indices(first, n_samples), _indices(second, n_samples)
    missing = (
        np.zeros(n_samples, dtype=bool) if no_signal is None else np.asarray(no_signal, dtype=bool)
    )
    if missing.shape != (n_samples,):
        raise ValueError("no_signal长度不符")
    distances = nearest_sample_distance(b, a)
    correct = distances < 0.15 * fs
    agreed = b[correct]
    repeated = (
        np.r_[False, np.diff(agreed) < int(np.floor(0.15 * fs + 0.5))]
        if len(agreed)
        else np.empty(0, bool)
    )
    agreed = agreed[~repeated]
    adjacent = np.zeros(len(b), dtype=bool)
    quality = np.zeros(n_samples, dtype=bool)
    if len(b) >= 3:
        for i in range(len(b)):
            adjacent[i] = np.all(correct[max(0, i - 1) : min(len(b), i + 2)])
            if adjacent[i]:
                start = 0 if i == 0 else b[i - 1] + 1
                stop = n_samples if i == len(b) - 1 else b[i + 1]
                quality[start:stop] = True
    quality &= ~missing
    return {
        "agreed_indices": agreed,
        "second_correct": correct,
        "nearest_distance_samples": distances,
        "adjacent_beat_quality": adjacent,
        "source_quality": quality,
    }


def paper_window_quality(first, second, n_samples, fs=125, no_signal=None):
    """按论文20秒/5秒重叠文字保守重建，双向检查每个候选，非归档源码。

    含无信号/空候选/任何方向不一致→该整窗排除；坏窗在重叠区优先。
    局部闭窗内寻找匹配；未覆盖尾部排除。所有这些操作选择显式记录，
    不把当前源码未启用的bsqi函数当论文等价：其no_signal分支实际置True。
    """
    a, b = _indices(first, n_samples), _indices(second, n_samples)
    missing = (
        np.zeros(n_samples, dtype=bool) if no_signal is None else np.asarray(no_signal, dtype=bool)
    )
    if fs != 125 or missing.shape != (n_samples,):
        raise ValueError("限定125Hz、等长掩码")
    covered = np.zeros(n_samples, dtype=bool)
    failed = np.zeros(n_samples, dtype=bool)
    windows = []
    span, step = 20 * fs, 15 * fs
    for start in range(0, n_samples - span, step):
        end = start + span
        aa, bb = a[(a >= start) & (a <= end)], b[(b >= start) & (b <= end)]
        bad_a = nearest_sample_distance(aa, bb) >= 0.15 * fs
        bad_b = nearest_sample_distance(bb, aa) >= 0.15 * fs
        signal_missing = bool(missing[start : end + 1].any())
        passed = bool(
            len(aa) and len(bb) and not bad_a.any() and not bad_b.any() and not signal_missing
        )
        covered[start : end + 1] = True
        if not passed:
            failed[start : end + 1] = True
        windows.append(
            {
                "start": start,
                "end_inclusive": end,
                "passed": passed,
                "first_count": len(aa),
                "second_count": len(bb),
                "first_unmatched": int(bad_a.sum()),
                "second_unmatched": int(bad_b.sum()),
                "no_signal": signal_missing,
            }
        )
    return {"quality": covered & ~failed & ~missing, "windows": windows}
