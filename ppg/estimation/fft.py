# SPDX-License-Identifier: GPL-3.0-or-later
from dataclasses import replace

import numpy as np
from scipy.signal import find_peaks

from ..core.settings import CONFIG
from ..core.types import EstimationResult, RateCandidate, RespiratorySpectrum, WindowEstimate
from ..core.windowing import iter_windows


def spectrum(y, fs, lower_hz, upper_hz):
    f = np.fft.rfftfreq(len(y), 1 / fs)
    if not np.isfinite(y).all() or np.ptp(y) <= 1e-12:
        return f, np.full_like(f, np.nan), np.nan
    p = np.abs(np.fft.rfft((y - y.mean()) * np.hamming(len(y)))) ** 2
    band = (f >= lower_hz) & (f <= upper_hz)
    if not band.any():
        raise ValueError("Empty spectral band")
    rate = 60 * f[np.flatnonzero(band)[np.argmax(p[band])]]
    return f, p, float(rate)


def candidate_spectrum(f, power, cfg=CONFIG):
    """在完整FFT上找真实局部峰，再过滤原搜索范围，避免截断边缘伪峰。"""
    if not np.isfinite(power).all():
        return []
    band = (f >= cfg.lower_hz) & (f <= cfg.upper_hz)
    maximum = float(power[band].max())
    if maximum <= 0:
        return []
    peaks, properties = find_peaks(
        power,
        prominence=cfg.candidate_prominence_fraction * maximum,
        distance=cfg.candidate_distance_bins,
    )
    result = []
    for j, k in enumerate(peaks):
        if not band[k]:
            continue
        # 通路内部归一化，三个通路在最终评分中仍等权；不引入方案3的通路权重。
        relative = float(power[k] / maximum)
        prominence = float(properties["prominences"][j] / maximum)
        confidence = float(np.sqrt(relative * prominence))
        result.append(RateCandidate(float(f[k] * 60), confidence, int(k), relative, prominence))
    result.sort(key=lambda c: c.confidence, reverse=True)
    return result[: cfg.candidate_count]


def estimate(extracted, cfg=CONFIG):
    windows = []
    for start, end, values, bad in iter_windows(extracted, cfg.window_s, cfg.step_s):
        rates, spectra = {}, {}
        for name, y in values.items():
            f, p, rates[name] = spectrum(y, extracted.signals[name].fs, cfg.lower_hz, cfg.upper_hz)
            spectra[name] = RespiratorySpectrum(f, p)
        windows.append(WindowEstimate(start, end, rates, {}, any(bad.values()), bad, spectra))
    return EstimationResult(
        extracted.record_id, tuple(extracted.signals), "spectra", tuple(windows), "fft"
    )


def select_candidates(estimated, cfg=CONFIG):
    windows = []
    for w in estimated.windows:
        peaks = {
            name: tuple(candidate_spectrum(s.frequencies_hz, s.power, cfg))
            for name, s in w.spectra.items()
        }
        windows.append(replace(w, candidates=peaks))
    return replace(estimated, mode="candidates", windows=tuple(windows))
