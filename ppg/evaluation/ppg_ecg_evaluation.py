"""第十一课：固定源码的共同纳入、逐搏评分及50Hz HR评价。

Derived from assess_beat_detectors.m, Copyright (c) 2022 Peter H. Charlton.
SPDX-License-Identifier: GPL-3.0-or-later
Commit c397be7afc0d8a1601a85cd673718372e40f1f59.
Finite 100Hz PPG/125Hz ECG paths; quality strategy='none' unless explicit flags supplied.
Source-nearest metrics include a duplicate-match audit; not automatic ground-truth certification.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..estimation.ppg_heart_rate import calc_hrs_from_beat_timings
from .ppg_ecg_alignment import matlab_round


def _times(values):
    t = np.asarray(values, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or np.any(t < 0) or np.any(np.diff(t) <= 0):
        raise ValueError("事件秒须一维有限、非负、严格递增")
    return t


def create_inclusion(beat_times, ppg_excluded, ecg_excluded, ppg_fs=100, ecg_fs=125):
    """分别查两通道round(t*fs)位置；0和共同末时刻严格排除。

    不直接对100Hz/125Hz掩码按下标相与，不用事件序号zip两组候选。
    返回逐事件共同纳入以及范围/每通道排除，供审计排除原因。
    """
    t = _times(beat_times)
    p = np.asarray(ppg_excluded, dtype=bool)
    e = np.asarray(ecg_excluded, dtype=bool)
    if p.ndim != 1 or e.ndim != 1 or not len(p) or not len(e) or (ppg_fs, ecg_fs) != (100, 125):
        raise ValueError("本课需非空100/125Hz一维排除掩码")
    end = min((len(p) - 1) / ppg_fs, (len(e) - 1) / ecg_fs)
    in_range = (t > 0) & (t < end)
    p_bad = np.ones(len(t), dtype=bool)
    e_bad = p_bad.copy()
    p_bad[in_range] = p[matlab_round(t[in_range] * ppg_fs).astype(int)]
    e_bad[in_range] = e[matlab_round(t[in_range] * ecg_fs).astype(int)]
    return {
        "included": ~p_bad & ~e_bad,
        "in_range": in_range,
        "ppg_excluded_at_event": p_bad,
        "ecg_excluded_at_event": e_bad,
        "common_end_s": end,
    }


def source_beat_metrics(ppg_times, ecg_times, tolerance=0.15):
    """按原源码对每个参考找最近PPG（同距首项），严格<.15秒。

    不擅自变成一对一算法；重复使用同一PPG的次数单列。
    退化输入明确给NaN；0正确且两边非空时F1保留源码0/0→NaN。
    """
    p, e = _times(ppg_times), _times(ecg_times)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("匹配容许窗须正数")
    nearest = np.full(len(e), -1, int)
    distances = np.full(len(e), np.inf)
    if len(p) and len(e):
        matrix = np.abs(p[:, None] - e[None, :])
        nearest = np.argmin(matrix, axis=0)
        distances = matrix[nearest, np.arange(len(e))]
    correct = distances < tolerance
    matched = nearest[correct]
    matched_unique = np.unique(matched)
    repeats = len(matched) - len(matched_unique)
    count = int(correct.sum())
    se = 100 * count / len(e) if len(e) else np.nan
    ppv = 100 * count / len(p) if len(p) else np.nan
    f1 = 2 * se * ppv / (se + ppv) if se + ppv > 0 else np.nan
    unmatched_ppg = np.ones(len(p), bool)
    unmatched_ppg[matched_unique] = False
    return {
        "n_ref": len(e),
        "n_ppg": len(p),
        "source_n_correct": count,
        "se_percent": se,
        "ppv_percent": ppv,
        "f1_percent": f1,
        "unmatched_reference_count": int((~correct).sum()),
        "unmatched_ppg_count": int(unmatched_ppg.sum()),
        "duplicate_reference_assignments": repeats,
        "source_counts_allow_standard_tp_fp_fn": repeats == 0,
        "reference_matched": correct,
        "nearest_ppg_index": nearest,
        "nearest_distance_s": distances,
        "ppg_unmatched": unmatched_ppg,
    }


def source_grid_50(end):
    """MATLAB 0:.02:end，end为PPG100Hz样本秒；可在0.02网格之间终止。

    网格两端向中间生成，插值后才round到百分之一秒。任意端点不在支持范围。
    """
    cents = round(end * 100)
    if end < 0 or abs(end * 100 - cents) > 1e-8:
        raise ValueError("50Hz网格仅支持100Hz样本端点")
    n = cents // 2
    last = end if cents % 2 == 0 else n * 0.02
    grid = np.empty(n + 1)
    k = np.arange(n // 2 + 1)
    grid[k] = k * 0.02
    grid[n - k] = last - k * 0.02
    if n % 2 == 0:
        grid[n // 2] = last / 2
    return grid


def previous_series(times, values, grid, drop_nan):
    """源码previous：HR删NaN后保持，quality不删；两端范围外NaN。"""
    t = _times(times)
    values = np.asarray(values, dtype=float)
    if values.shape != t.shape or np.isinf(values).any():
        raise ValueError("保持值形状需等长，只允许有限/NaN")
    if drop_nan:
        valid = ~np.isnan(values)
        t = t[valid]
        values = values[valid]
    output = np.full(len(grid), np.nan)
    if len(t) >= 2:
        valid = (grid >= t[0]) & (grid <= t[-1])
        indices = np.searchsorted(t, grid[valid], side="right") - 1
        output[valid] = values[indices]
    return output


def centered_quality_min(values, width=400):
    """原movmin居中偶数窗：前200/后199，端点缩窗；忽略NaN。

    该运算不是第七课的前8秒全部采样检查，也不是ECG新质量判定。
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or width < 1:
        raise ValueError("质量序列须一维、窗口正整数")
    before = width // 2
    after = width - before - 1
    padded = np.pad(np.where(np.isnan(x), np.inf, x), (before, after), constant_values=np.inf)
    result = sliding_window_view(padded, width).min(axis=-1)
    result[~np.isfinite(result)] = np.nan
    return result


def evaluate_record(ppg_times, ecg_times, ppg_excluded, ecg_excluded, ppg_quality=None):
    """单记录当前源码操作性评价；输入为已对齐事件秒及各自采样掩码。

    PPG quality默认全True仅表示none策略，不代表波形高质量。
    返回所有纳入/匹配/HR中间数组与覆盖分母；不优化时延、不改质量规则。
    """
    p, e = _times(ppg_times), _times(ecg_times)
    if len(p) < 2 or len(e) < 2:
        raise ValueError("本课完整评价只支持每通道至少两搏；退化评分可独立调用")
    q = np.ones(len(p), bool) if ppg_quality is None else np.asarray(ppg_quality, dtype=bool)
    if q.shape != p.shape:
        raise ValueError("PPG质量必须逐候选等长")
    pi = create_inclusion(p, ppg_excluded, ecg_excluded)
    ei = create_inclusion(e, ppg_excluded, ecg_excluded)
    p_good = pi["included"] & q
    pp = p[p_good]
    ee = e[ei["included"]]
    beat = source_beat_metrics(pp, ee)
    end = float(p[-1])
    hrp = calc_hrs_from_beat_timings(p, p_good, signal_end=end)
    hre = calc_hrs_from_beat_timings(e, ei["included"], signal_end=end)
    raw_grid = source_grid_50(end)
    grid = matlab_round(raw_grid * 100) / 100
    held_p = previous_series(p, hrp, raw_grid, True)
    held_e = previous_series(e, hre, raw_grid, True)
    held_q = previous_series(p, p_good, raw_grid, False)
    moving_q = centered_quality_min(held_q)
    supports = [np.flatnonzero(np.isfinite(x)) for x in [held_p, held_e, moving_q]]
    if all(len(s) for s in supports):
        start = max(grid[s[0]] for s in supports)
        stop = min(grid[s[-1]] for s in supports)
        trimmed = (grid >= start) & (grid <= stop)
    else:
        start = stop = np.nan
        trimmed = np.zeros(len(grid), bool)
    selected = trimmed & (moving_q == 1)
    errors = held_p[selected] - held_e[selected]
    source_nonfinite = int(
        np.count_nonzero(
            ~np.isfinite(errors) | ~np.isfinite(held_e[selected]) | (held_e[selected] <= 0)
        )
    )
    # 不额外按误差大小/是否有限挑掉原函数已选择的点；如出现非有限明确上报。
    with np.errstate(divide="ignore", invalid="ignore"):
        hr_metrics = {
            "bias_bpm": float(np.mean(errors)) if len(errors) else np.nan,
            "mae_bpm": float(np.mean(np.abs(errors))) if len(errors) else np.nan,
            "mape_percent": float(100 * np.mean(np.abs(errors) / held_e[selected]))
            if len(errors)
            else np.nan,
            "within5_percent": float(100 * np.mean(np.abs(errors) < 5)) if len(errors) else np.nan,
        }
    n = len(ppg_excluded)
    full_record_50hz_count = (
        int(
            np.floor(
                min((len(ppg_excluded) - 1) / 100, (len(ecg_excluded) - 1) / 125) * 50 + 0.00000001
            )
        )
        + 1
    )
    # 100Hz全记录采样点口径，非作者IBI加总的持续时间，显式标单位与分母。
    common_samples = create_inclusion(np.arange(n) / 100, ppg_excluded, ecg_excluded)["included"]
    metrics = {
        "ppg_candidates_total": len(p),
        "reference_candidates_total": len(e),
        "ppg_included_count": int(p_good.sum()),
        "reference_included_count": int(ei["included"].sum()),
        **{k: v for k, v in beat.items() if not isinstance(v, np.ndarray)},
        "common_100hz_samples": int(common_samples.sum()),
        "total_100hz_samples": n,
        "common_100hz_fraction": float(common_samples.mean()),
        "hr_grid_total": len(grid),
        "hr_trimmed_grid_count": int(trimmed.sum()),
        "hr_selected_count": int(selected.sum()),
        "hr_selected_fraction_of_source_grid": float(selected.mean()),
        "full_record_50hz_grid_total": full_record_50hz_count,
        "hr_selected_fraction_of_full_record_grid": float(selected.sum() / full_record_50hz_count),
        "hr_selected_seconds_at_50hz": float(selected.sum() / 50),
        "hr_selected_fraction_of_trimmed_grid": float(selected.sum() / trimmed.sum())
        if trimmed.any()
        else np.nan,
        "source_hr_nonfinite_or_nonpositive_count": source_nonfinite,
        **hr_metrics,
    }
    return {
        "metrics": metrics,
        "ppg_inclusion": p_good,
        "reference_inclusion": ei["included"],
        "ppg_times_included": pp,
        "reference_times_included": ee,
        "beat": beat,
        "common_100hz": common_samples,
        "ppg_window_hr": hrp,
        "reference_window_hr": hre,
        "hr_grid_time": grid,
        "held_ppg_hr": held_p,
        "held_reference_hr": held_e,
        "held_quality": held_q,
        "moving_quality": moving_q,
        "hr_trimmed": trimmed,
        "hr_selected": selected,
        "ppg_inclusion_details": pi,
        "reference_inclusion_details": ei,
    }
