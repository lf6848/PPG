"""在所有通路和阶数上同时求幅度中位数，最后只选一次峰。"""

import numpy as np

from ..core.types import FusedWindow, FusionResult


class ARMedianFusion:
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
                peak = int(np.argmax(median))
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
        return FusionResult(estimation.record_id, tuple(windows), "ar_median")
