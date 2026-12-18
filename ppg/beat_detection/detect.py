import numpy as np

from ..core.beats import BeatResult
from ..preprocessing.preprocess_ppg import preprocess_bidmc
from ..preprocessing.protocols import intervals
from .ims import ims_segments
from .msptd import detect_in_protocol_windows
from .msptd_detector import detect_msptd
from .ppg_fiducials import calc_mid_amp_points
from .recovery import recover_pulses


def msptd_peak_times(record):
    """SQI 的第二组检测。直接取 MSPTD 峰，省去 HR 专用的外窗门控。"""
    wave = preprocess_bidmc(record.values, record.fs)
    return record.start_s + detect_msptd(wave["filtered"])["peaks"] / wave["fs"]


def detect(signal, detector, recovery, cfg):
    x, fs = signal.values, signal.fs
    if detector == "msptd":
        if recovery or fs != 100:
            raise ValueError("MSPTD requires its 100 Hz profile without R")
        result = detect_in_protocol_windows(x, ~signal.valid)
        excluded = result["excluded"]
        return BeatResult(
            signal,
            detector,
            result["pairs"],
            result["mid_amps"],
            excluded,
            intervals(excluded, fs),
            {"windows": result["windows"]},
        )
    if detector != "ims" or fs != 300:
        raise ValueError("Expected IMS 300 Hz profile")
    pairs, diag = ims_segments(x, fs, diagnostics=True)
    if recovery:
        pairs, log = recover_pulses(x, pairs, diag["rejected"], signal.guarded, fs, cfg)
        if len(log):
            log["peak_time_s"] += signal.record.start_s
        diag["recovery_log"] = log
    spans = [tuple(v / fs) for v in diag["large"]]
    for a, b in diag["clipped"]:
        spans.append((max(0, a / fs - 2.4), min((len(x) - 1) / fs, b / fs + 2.4)))
    times = pairs[:, 1] / fs
    for j, duration in enumerate(np.diff(times)):
        if duration < 0.23 or duration > 2.4:
            spans.append((times[j], times[j + 1]))
    spans.extend(map(tuple, signal.guarded))
    excluded = ~signal.valid
    for a, b in spans:
        excluded[int(np.ceil(a * fs)) : int(np.floor(b * fs)) + 1] = True
    mids = calc_mid_amp_points(x, pairs[:, 1], pairs[:, 0])
    return BeatResult(
        signal, detector, pairs, mids, excluded, np.asarray(spans).reshape(-1, 2), diag
    )
