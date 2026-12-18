"""Pimentel 2017 III-A。匹配与非平线比例可单独用于其他两组峰。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SQISettings:
    threshold: float = 0.90
    tolerance_s: float = 0.15
    flat_fraction: float = 0.005

    def __post_init__(self):
        for value in vars(self).values():
            if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
                raise ValueError("Expected finite nonnegative SQI settings")
        if self.threshold > 1 or self.flat_fraction > 1:
            raise ValueError("SQI threshold and flat fraction must be in [0, 1]")


def flat_mask(x, fs, fraction, min_duration_s):
    """工程重建。幅度越出滞回带才更新锚点，按首末点时差判定平线。"""
    low, high = np.percentile(x, [5, 95])
    limit = fraction * (high - low)
    flat = np.zeros(len(x), dtype=bool)
    anchor = 0
    for i in range(1, len(x) + 1):
        if i == len(x) or abs(x[i] - x[anchor]) > limit:
            if (i - 1 - anchor) / fs >= min_duration_s:
                flat[anchor:i] = True
            anchor = i
    return flat


def score(first, second, flat, settings=None):
    """输入同一半开窗内两组递增峰时刻（秒）和原始样本平线掩码。"""
    if settings is None:
        settings = SQISettings()
    first, second = np.asarray(first, float), np.asarray(second, float)
    for peaks in (first, second):
        if peaks.ndim != 1 or not np.isfinite(peaks).all() or np.any(np.diff(peaks) <= 0):
            raise ValueError("Expected strictly increasing finite peak times")
    flat = np.asarray(flat)
    if flat.ndim != 1 or flat.dtype != bool or not len(flat):
        raise ValueError("Expected a non-empty boolean flat mask")
    i = j = matches = 0
    while i < len(first) and j < len(second):
        delta = first[i] - second[j]
        if abs(delta) <= settings.tolerance_s + 1e-12:
            i += 1
            j += 1
            matches += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    n1, n2 = len(first), len(second)
    f1 = 2 * matches / (n1 + n2) if n1 + n2 else 0.0
    nonflat = int(np.count_nonzero(~flat))
    k = nonflat / len(flat)
    # F1 × K 只在最后除一次，避免两次舍入把阈值上的窗判低。
    sqi = 2 * matches * nonflat / ((n1 + n2) * len(flat)) if n1 + n2 else 0.0
    return {
        "n1": n1,
        "n2": n2,
        "matches": matches,
        "f1": f1,
        "samples": len(flat),
        "flat_samples": len(flat) - nonflat,
        "k": k,
        "sqi": sqi,
        "passed": sqi >= settings.threshold,
    }


@dataclass(frozen=True)
class WindowSQI:
    """整条记录先确定平线，跨窗段只计入窗内的样本。"""

    first_s: np.ndarray
    second_s: np.ndarray
    raw_s: np.ndarray
    flat: np.ndarray
    settings: SQISettings

    @classmethod
    def prepare(cls, beats, second_s, cfg, settings):
        record = beats.signal.record
        flat = flat_mask(
            record.values, record.fs, settings.flat_fraction, cfg.flat_min_endpoint_duration_s
        )
        return cls(beats.peak_times, second_s, record.time_s, flat, settings)

    def __call__(self, start, end):
        def crop(t, values):
            a, b = np.searchsorted(t, [start, end])
            return values[a:b]

        return score(
            crop(self.first_s, self.first_s),
            crop(self.second_s, self.second_s),
            crop(self.raw_s, self.flat),
            self.settings,
        )
