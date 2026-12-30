"""在分窗前离线处理 4 Hz 调制信号。缺失区间两侧独立滤波。"""

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

FS = 4
ORDER = 2
PADLEN = 9  # 二阶 Butterworth 单段 SOS 的默认奇对称延拓长度


def validate_cutoff(cutoff_hz):
    if type(cutoff_hz) not in (int, float) or not 0 < cutoff_hz < FS / 2:
        raise ValueError("Expected 0 < modulation_highpass_hz < 2 Hz")


def highpass_modulation(extracted, cutoff_hz):
    """整段前后向高通，短段原样保留。复制输出，避免改写未滤波的缓存。"""
    validate_cutoff(cutoff_hz)
    sos = butter(ORDER, cutoff_hz, fs=FS, btype="highpass", output="sos")
    grid = next(iter(extracted.signals.values())).time_s
    signals = {}
    for name, s in extracted.signals.items():
        if s.fs != FS or not np.array_equal(s.time_s, grid):
            raise ValueError("Expected a common 4 Hz modulation grid")
        y = s.values.copy()
        edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(y), False])).reshape(-1, 2)
        for start, stop in edges:
            if stop - start <= PADLEN:
                continue
            segment = y[start:stop]
            # 常量段理论输出为零，避免数值残差被逐窗标准化放大。
            y[start:stop] = (
                0.0 if np.ptp(segment) == 0 else sosfiltfilt(sos, segment, padlen=PADLEN)
            )
        signals[name] = replace(s, values=y)

    raw = pd.DataFrame({"time_s": grid, **{k: s.values for k, s in extracted.signals.items()}})
    settings = {
        "method": "butter_sosfiltfilt",
        "order": ORDER,
        "cutoff_hz": cutoff_hz,
        "padlen": PADLEN,
    }
    return replace(
        extracted,
        signals=signals,
        extractor=extracted.extractor + "_highpass",
        details={**extracted.details, "unfiltered": raw, "highpass": settings},
    )
