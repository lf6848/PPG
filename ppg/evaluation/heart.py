"""离线参考，复用原课件的 480 s 协议。"""

from ..preprocessing.charlton_mask import identify_flat_no_signal
from .ecg_agreement import ecg_agreement, paper_window_quality
from .ecg_jqrs_reference import detect_jqrs_segments
from .ecg_rpeak_reference import detect_rpeak_windows
from .ppg_ecg_alignment import align_ppg_ecg
from .ppg_ecg_evaluation import evaluate_record


def evaluate_ecg(beats, ecg, *, paper_quality=False, variable_lag=False):
    if beats.detector != "msptd" or len(ecg) != 60001 or len(beats.excluded) != 48001:
        raise ValueError("Requires synchronous 480 s MSPTD and 125 Hz ECG")
    a = detect_jqrs_segments(ecg)["r_indices"]
    b = detect_rpeak_windows(ecg)["r_indices"]
    flat = identify_flat_no_signal(ecg, 125)["no_signal"]
    agreement = ecg_agreement(a, b, len(ecg), no_signal=flat)
    quality = (
        paper_window_quality(a, b, len(ecg), no_signal=flat)["quality"]
        if paper_quality
        else agreement["source_quality"]
    )
    aligned = align_ppg_ecg(
        beats.midpoints, agreement["agreed_indices"], ~quality, variable_lag=variable_lag
    )
    return evaluate_record(
        beats.midpoints / 100,
        aligned["aligned_ecg_indices"] / 125,
        beats.excluded,
        aligned["aligned_excluded"],
    )
