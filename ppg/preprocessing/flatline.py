# SPDX-License-Identifier: GPL-3.0-or-later
import itertools

import numpy as np

from ..core.settings import CONFIG


def raw_flat_intervals(x, fs=125.0, cfg=CONFIG):
    """在原始量化样本检测严格平线；按首末样本时差定义0.2秒门槛。"""
    x = np.asarray(x, float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite one-dimensional raw PPG")
    if not len(x):
        return np.empty((0, 2))
    edges = np.r_[0, np.flatnonzero(np.diff(x) != 0) + 1, len(x)]
    intervals = []
    for a, stop in itertools.pairwise(edges):
        b = stop - 1
        if (b - a) / fs + 1e-12 >= cfg.flat_min_endpoint_duration_s:
            intervals.append((a / fs, b / fs))
    return np.asarray(intervals, float).reshape(-1, 2)
