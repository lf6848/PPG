"""在相同记录、窗口和参考上分离误差变化与覆盖变化。"""

import numpy as np


def compare(base, other, evaluation_start_s=64.0):
    for key in ("start_s", "end_s", "reference_brpm"):
        if not np.array_equal(base[key].to_numpy(), other[key].to_numpy(), equal_nan=True):
            raise ValueError("Expected matched windows and identical references")
    ref = base.reference_brpm.to_numpy()
    x, y = base.rr_brpm.to_numpy(), other.rr_brpm.to_numpy()
    use = (base.end_s.to_numpy() >= evaluation_start_s) & np.isfinite(ref)
    a, b = np.isfinite(x) & use, np.isfinite(y) & use

    def scores(values, mask):
        if not mask.any():
            return {"n": 0, "mae": None, "rmse": None, "bias": None}
        e = values[mask] - ref[mask]
        return {
            "n": int(mask.sum()),
            "mae": np.abs(e).mean(),
            "rmse": np.sqrt(np.mean(e**2)),
            "bias": e.mean(),
        }

    return {
        "common_base": scores(x, a & b),
        "common_other": scores(y, a & b),
        "gained": scores(y, b & ~a),
        "lost": scores(x, a & ~b),
    }
