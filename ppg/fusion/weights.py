import numpy as np


def combine_quality(q, mode):
    if mode == "equal":
        return 1.0
    if mode == "combined":
        return float(
            np.cbrt(q["prominence"] * q["concentration"] * q["autocorrelation"]) * q["interval"]
        )
    if mode not in {
        "prominence",
        "concentration",
        "autocorrelation",
        "interval",
        "temporal",
        "jitter",
    }:
        raise ValueError("Unknown RQI weight mode: " + mode)
    return float(q[mode])
