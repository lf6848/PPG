"""在所有通路和阶数上同时求幅度中位数，最后只选一次峰。"""

import numpy as np
from scipy.signal import find_peaks

from ..core.types import FusedWindow, FusionResult
from ..estimation.burg import GRID_SIZE, amplitude_response


def local_peaks(ar, median):
    """补算带外相邻格以验证端点。候选仍限于带内，等高时低频优先。"""
    endpoints = np.rint(ar.frequencies_hz[[0, -1]] * GRID_SIZE / 4).astype(int)
    neighbors = endpoints + [-1, 1]
    # 实系数谱在 Nyquist 频率处镜像对称。
    neighbors = np.minimum(neighbors, GRID_SIZE - neighbors)
    outside = np.median(amplitude_response(ar.coefficients, neighbors), axis=(0, 1))
    peaks = find_peaks(np.r_[outside[0], median, outside[1]])[0] - 1
    return peaks[np.argsort(-median[peaks], kind="stable")]


class ARMedianFusion:
    def __init__(self, *, local=False):
        self.local = local

    def fuse(self, estimation):
        if estimation.estimator != "burg" or set(estimation.channels) != {"RIIV", "RIAV", "RIFV"}:
            raise ValueError("Expected three Burg channels")
        windows = []
        for w in estimation.windows:
            rr = np.nan
            details = dict(w.sqi)
            if not w.sqi["passed"]:
                reason = "low_sqi"
            elif w.artifact:
                reason = "artifact"
            elif w.ar is None:
                reason = "missing_or_constant_modulation"
            else:
                median = w.ar.median_amplitude
                maximum = int(np.argmax(median))
                if self.local:
                    peaks = local_peaks(w.ar, median)
                    details.update(
                        band_max_brpm=w.ar.frequencies_hz[maximum] * 60,
                        local_peaks_brpm=w.ar.frequencies_hz[peaks] * 60,
                    )
                    peak = int(peaks[0]) if len(peaks) else None
                else:
                    peak = maximum
                if peak is None:
                    reason = "no_local_peak"
                else:
                    rr = float(w.ar.frequencies_hz[peak] * 60)
                    details.update(peak_index=peak, peak_amplitude=median[peak])
                    reason = "accepted"
            windows.append(
                FusedWindow(
                    w.start_s,
                    w.end_s,
                    w.rates,
                    w.rates,
                    np.nan,
                    np.nan,
                    rr,
                    w.artifact or not w.sqi["passed"],
                    reason,
                    details,
                )
            )
        method = "ar_local" if self.local else "ar_median"
        return FusionResult(estimation.record_id, tuple(windows), method)
