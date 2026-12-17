import numpy as np
import pandas as pd

from ..quality.hr_gate import mask_hr_queries_by_exclusion
from .ppg_heart_rate import calc_hrs_from_beat_timings, generate_hr_signal


def estimate_hr(beats, window_s=8, grid_fs=1):
    s = beats.signal
    duration = (len(s.values) - 1) / s.fs
    times = beats.midpoints / s.fs
    per_beat = calc_hrs_from_beat_timings(
        times, beats.valid, signal_end=duration, win_durn=window_s
    )
    held = generate_hr_signal(times, per_beat, signal_end=duration, grid_fs=grid_fs)
    allowed = mask_hr_queries_by_exclusion(held["time"], beats.excluded, s.fs, window_s)
    return pd.DataFrame(
        {
            "time_s": held["time"] + s.record.start_s,
            "held_bpm": held["hr"],
            "allowed": allowed,
            "hr_bpm": np.where(allowed, held["hr"], np.nan),
        }
    )
