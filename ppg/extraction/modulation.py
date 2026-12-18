"""三路共享配对与网格。RIIV 和 RIAV 使用保留基线的振幅。"""

import numpy as np

from ..core.types import ExtractionResult, RespiratorySignal
from .berger import berger_period


def interpolate(times, values, grid):
    return np.interp(grid, times, values, left=np.nan, right=np.nan)


def riav(beats, times, grid, fs):
    return interpolate(times, beats.peak_values - beats.trough_values, grid)


def riiv(beats, times, grid, fs):
    return interpolate(times, beats.peak_values, grid)


def rifv(beats, times, grid, fs):
    return berger_period(times, grid, fs)


CHANNELS = {"RIAV": riav, "RIIV": riiv, "RIFV": rifv}


def extract(beats, channels, cfg, *, pimentel=False):
    s = beats.signal
    record = s.record
    grid = np.arange(int(np.floor((len(s.values) - 1) / s.fs * cfg.trend_fs)) + 1) / cfg.trend_fs
    times = beats.peaks / s.fs
    margin = 0.0 if pimentel else cfg.artifact_feature_margin_s
    invalid = np.zeros(len(grid), bool)
    for a, b in s.guarded if beats.detector == "ims" else beats.artifacts:
        invalid |= (grid >= a - margin) & (grid <= b + margin)
    signals = {}
    for name in channels:
        if len(times) < 2:
            y = np.full_like(grid, np.nan)
        elif pimentel and name == "RIFV":
            # II-A 的间期 t[j+1]-t[j] 记在左峰 t[j]，不使用 Berger。
            y = interpolate(times[:-1], np.diff(times), grid)
        else:
            y = CHANNELS[name](beats, times, grid, cfg.trend_fs)
        y[invalid] = np.nan
        signals[name] = RespiratorySignal(
            grid + record.start_s, y, cfg.trend_fs, "s" if name == "RIFV" else "device_scale"
        )
    details = dict(
        pairs=beats.pairs,
        wave_fs=s.fs,
        raw_flat_intervals=s.raw_flat + record.start_s,
        **beats.diagnostics,
    )
    return ExtractionResult(
        record.record_id,
        record.start_s,
        record.end_s,
        signals,
        beats.detector + ("_linear" if pimentel else ""),
        # 论文路径由窗口 SQI 门控，避免叠加 Karlen 路径的伪差拒报。
        np.empty((0, 2)) if pimentel else beats.artifacts + record.start_s,
        margin,
        details,
    )
