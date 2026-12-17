"""六类无需参考的工程RQI；公式/边界见本轮RQI研究课件，不冒充论文逐字复现。"""

import numpy as np
from scipy.signal import find_peaks


def spectral_quality(y, fs, frequencies, power, lower_hz=0.067, upper_hz=1.08, half_width_bins=1):
    f = np.asarray(frequencies)
    p = np.asarray(power)
    x = np.asarray(y, float)
    band = (f >= lower_hz) & (f <= upper_hz)
    if not band.any():
        raise ValueError("Empty respiratory frequency band")
    missing = {"prominence": 0.0, "concentration": 0.0, "autocorrelation": 0.0}
    if not np.isfinite(x).all() or not np.isfinite(p).all() or p[band].sum() <= 0:
        return missing
    k = np.flatnonzero(band)[np.argmax(p[band])]
    peaks, props = find_peaks(p, prominence=0)
    pos = np.flatnonzero(peaks == k)
    prominence = float(props["prominences"][pos[0]] / p[k]) if len(pos) and p[k] > 0 else 0.0
    neighborhood = band & (np.abs(np.arange(len(p)) - k) <= half_width_bins)
    concentration = float(p[neighborhood].sum() / p[band].sum())
    centered = x - x.mean()
    ac = np.correlate(centered, centered, mode="full")[len(x) - 1 :]
    lo = max(1, int(np.ceil(fs / upper_hz)))
    hi = min(len(x) // 2, int(np.floor(fs / lower_hz)))
    periodicity = float(np.max(ac[lo : hi + 1]) / ac[0]) if hi >= lo and ac[0] > 0 else 0.0
    return {
        "prominence": float(np.clip(prominence, 0, 1)),
        "concentration": float(np.clip(concentration, 0, 1)),
        "autocorrelation": float(np.clip(periodicity, 0, 1)),
    }


def interval_anomalies(peak_times, history_beats=8, ratio_min=0.5, ratio_max=1.5):
    """每个IBI只与它之前最多8个生理范围内IBI比较，未借助人工脉搏标签。"""
    t = np.asarray(peak_times, float)
    ibi = np.diff(t)
    bad = np.zeros(len(ibi), bool)
    for j, v in enumerate(ibi):
        history = ibi[max(0, j - history_beats) : j]
        history = history[(history >= 0.23) & (history <= 2.4)]
        bad[j] = v < 0.23 or v > 2.4
        if len(history) >= 3:
            bad[j] |= not ratio_min <= v / np.median(history) <= ratio_max
    return t[:-1], t[1:], bad


def temporal_quality(current_rate, past_rates, scale_brpm=3.75):
    if not np.isfinite(current_rate):
        return 0.0
    past = np.asarray(past_rates, float)
    past = past[np.isfinite(past)]
    return float(np.exp(-abs(current_rate - np.median(past)) / scale_brpm)) if len(past) else 1.0
