"""窗口和质量上下文，不在此融合通路或读取参考。"""

import numpy as np


def hit(intervals, start, end, margin):
    return bool(
        len(intervals)
        and np.any((intervals[:, 0] < end + margin) & (intervals[:, 1] >= start - margin))
    )


def iter_windows(extracted, window_s, step_s):
    if window_s <= 0 or step_s <= 0:
        raise ValueError("Window and step must be positive")
    count = int(np.floor((extracted.end_s - extracted.start_s - window_s) / step_s + 1e-9)) + 1
    for j in range(max(0, count)):
        # 与采样网格一样只加一次起点，避免非整秒起点在减窗长后丢失首点。
        start = extracted.start_s + j * step_s
        end = extracted.start_s + (window_s + j * step_s)
        common_bad = hit(extracted.artifacts, start, end, extracted.artifact_margin_s)
        values = {}
        channel_bad = {}
        for name, signal in extracted.signals.items():
            if signal.fs is None:
                raise ValueError(f"Expected a uniform signal: {name}")
            mask = (signal.time_s >= start) & (signal.time_s < end)
            y = signal.values[mask]
            expected = window_s * signal.fs
            if abs(expected - round(expected)) > 1e-9:
                raise ValueError("Window must contain an integer sample count")
            if len(y) != round(expected):
                raise ValueError(f"Incomplete grid for {name} at {end}")
            values[name] = y
            channel_bad[name] = common_bad or hit(
                signal.artifact_intervals, start, end, signal.artifact_margin_s
            )
        yield start, end, values, channel_bad
