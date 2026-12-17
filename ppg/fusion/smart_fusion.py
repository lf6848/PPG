"""均值＋样本SD门控，支持任意至少两条单值通路。"""

import numpy as np

from ..core.types import FusedWindow, FusionResult


class SmartFusion:
    name = "smart_fusion"

    def __init__(self, sd_limit=4.0):
        self.sd_limit = float(sd_limit)

    def fuse(self, estimated):
        if estimated.mode != "point":
            raise ValueError("smart_fusion expects point estimates, not candidate lists")
        if len(estimated.channels) < 2:
            raise ValueError("Consistency-based Smart Fusion requires at least two channels")
        windows = []
        for w in estimated.windows:
            rates = dict(w.rates)
            r = np.asarray([rates[n] for n in estimated.channels], float)
            if np.isfinite(r).all():
                mean = float(np.mean(r))
                sd = float(np.std(r, ddof=1))
            else:
                mean = sd = np.nan
            reason = (
                "missing_estimate"
                if not np.isfinite(r).all()
                else "signal_artifact"
                if w.artifact
                else "sd_disagreement"
                if sd > self.sd_limit
                else "accepted"
            )
            windows.append(
                FusedWindow(
                    w.start_s,
                    w.end_s,
                    rates,
                    rates,
                    mean,
                    sd,
                    mean if reason == "accepted" else np.nan,
                    w.artifact,
                    reason,
                )
            )
        return FusionResult(estimated.record_id, tuple(windows), self.name)
