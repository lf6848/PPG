import numpy as np
from scipy.signal import resample_poly

from ..core.beats import ProcessedSignal
from .charlton_mask import identify_flat_no_signal, resample_no_signal_125_to_100
from .flatline import raw_flat_intervals
from .preprocess_ppg import preprocess_bidmc


def intervals(mask, fs):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    edges[:, 1] -= 1
    return edges / fs


def prepare(record, detector, flat, cfg):
    if record.fs != 125 or (cfg.raw_fs, cfg.wave_fs, cfg.trend_fs) != (125, 300, 4):
        raise ValueError("BIDMC profiles require 125 Hz input and fixed internal grids")
    raw = record.values
    if detector == "msptd":
        missing = identify_flat_no_signal(raw, 125)["no_signal"]
        valid = ~resample_no_signal_125_to_100(missing)
        wave = preprocess_bidmc(raw)
        return ProcessedSignal(
            record,
            100,
            wave["filtered"],
            wave["resampled"],
            valid,
            intervals(missing, 125),
            intervals(~valid, 100),
        )
    if detector != "ims":
        raise ValueError("Unknown beat detector")
    spans = raw_flat_intervals(raw, 125, cfg)
    guarded = (
        spans + np.array([-1, 1]) * cfg.resample_filter_half_support_s if flat else np.empty((0, 2))
    )
    guarded[:, 0] = np.maximum(0, guarded[:, 0])
    x = resample_poly(raw, 12, 5)
    time = np.arange(len(x)) / cfg.wave_fs
    t = time[time <= record.end_s - record.start_s + 1e-9]
    x = x[: len(t)]
    valid = np.ones(len(t), bool)
    for a, b in guarded:
        valid[(t >= a) & (t <= b)] = False
    return ProcessedSignal(record, cfg.wave_fs, x, x, valid, spans, guarded)
