# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pandas as pd

from ..core.settings import CONFIG


def intersects(intervals, start, end):
    return bool(len(intervals) and np.any((intervals[:, 0] <= end) & (intervals[:, 1] >= start)))


def recover_pulses(x, pairs, rejected, flat_intervals=None, fs=300.0, cfg=CONFIG):
    """只搜索长间期内已有拒绝候选；无法证实时不补。局部历史不读取未来间期。"""
    x = np.asarray(x, float)
    pairs = np.asarray(pairs, int).reshape(-1, 2)
    blocked = (
        np.empty((0, 2)) if flat_intervals is None else np.asarray(flat_intervals).reshape(-1, 2)
    )
    if len(pairs) < 4:
        return pairs.copy(), pd.DataFrame()
    candidates = []
    for a, b in np.asarray(rejected, int).reshape(-1, 2):
        left = max(0, b - 10)
        right = min(len(x), b + 11)
        p = left + int(np.argmax(x[left:right]))
        candidates.append(p)
    candidates = np.unique(candidates)
    accepted = pairs[:, 1]
    events = []
    inserted = []
    for j in range(2, len(accepted)):
        left, right = accepted[j - 1 : j + 1]
        history = np.diff(accepted[max(0, j - cfg.local_history_beats - 1) : j]) / fs
        history = history[(history >= 0.23) & (history <= 2.4)]
        if len(history) < 3:
            continue
        median = float(np.median(history))
        gap = (right - left) / fs
        if not cfg.gap_ratio_min <= gap / median <= cfg.gap_ratio_max:
            continue
        previous = pairs[max(0, j - cfg.local_history_beats) : j]
        amp_ref = float(np.median(x[previous[:, 1]] - x[previous[:, 0]]))
        if amp_ref <= 0:
            continue
        valid = []
        for p in candidates[(candidates > left) & (candidates < right)]:
            first, second = (p - left) / fs, (right - p) / fs
            if min(first, second) < 0.24:
                continue
            if not (
                cfg.split_ratio_min <= first / median <= cfg.split_ratio_max
                and cfg.split_ratio_min <= second / median <= cfg.split_ratio_max
            ):
                continue
            onset = left + int(np.argmin(x[left : p + 1]))
            amp = float(x[p] - x[onset])
            ratio = amp / amp_ref
            if not cfg.recovery_amp_ratio_min <= ratio <= cfg.recovery_amp_ratio_max:
                continue
            duration = (p - onset) / fs
            if not 0.03 <= duration <= 0.6 * median:
                continue
            monotone = float(np.mean(np.diff(x[onset : p + 1]) >= -1e-12))
            if monotone < cfg.recovery_rise_monotone_fraction:
                continue
            if intersects(blocked, onset / fs, p / fs):
                continue
            score = -(
                abs(np.log(first / median))
                + abs(np.log(second / median))
                + 0.25 * abs(np.log(ratio))
            )
            valid.append(
                {
                    "peak_index": int(p),
                    "onset_index": onset,
                    "score": float(score),
                    "peak_time_s": p / fs,
                    "left_interval_s": first,
                    "right_interval_s": second,
                    "gap_s": gap,
                    "local_median_s": median,
                    "amplitude": amp,
                    "amplitude_ratio": ratio,
                    "monotone_fraction": monotone,
                }
            )
        valid.sort(key=lambda d: d["score"], reverse=True)
        if not valid:
            continue
        best = valid[0]
        if len(valid) > 1 and best["score"] - valid[1]["score"] < cfg.recovery_ambiguity_margin:
            events.append({**best, "status": "ambiguous_not_added"})
            continue
        inserted.append(best["peak_index"])
        events.append({**best, "status": "added"})
    if not inserted:
        return pairs.copy(), pd.DataFrame(events)
    mapping = {int(p): int(o) for o, p in pairs}
    all_peaks = np.sort(np.r_[accepted, np.asarray(inserted, int)])
    rebuilt = []
    for j, p in enumerate(all_peaks):
        previous = all_peaks[j - 1] if j else None
        # 仅新峰及它后面一搏的足点需要重建；其余保留基线精确下标。
        if p in mapping and (j == 0 or previous not in inserted):
            o = mapping[p]
        else:
            o = previous + int(np.argmin(x[previous : p + 1]))
        rebuilt.append((o, int(p)))
    return np.asarray(rebuilt, int), pd.DataFrame(events)
