"""多通路单值均值；与带SD拒绝的Smart Fusion分别注册。"""

import numpy as np

from ..core.types import FusedWindow, FusionResult


class MeanFusion:
    name = "mean"

    def fuse(self, estimated):
        if estimated.mode != "point":
            raise ValueError("mean expects point estimates; use a candidate-aware fuser")
        windows = []
        for w in estimated.windows:
            rates = dict(w.rates)
            r = np.asarray(list(rates.values()), float)
            valid = len(r) > 0 and np.isfinite(r).all()
            mean = float(r.mean()) if valid else np.nan
            sd = float(np.std(r, ddof=1)) if valid and len(r) > 1 else 0.0 if valid else np.nan
            reason = (
                "missing_estimate" if not valid else "signal_artifact" if w.artifact else "accepted"
            )
            value = mean if reason == "accepted" else np.nan
            windows.append(
                FusedWindow(w.start_s, w.end_s, rates, rates, mean, sd, value, w.artifact, reason)
            )
        return FusionResult(estimated.record_id, tuple(windows), self.name)
