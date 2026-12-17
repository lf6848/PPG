"""共同接口。下标以处理后采样网格为准，导出的秒数含记录起点。"""

from dataclasses import dataclass

import numpy as np

from .types import PPGRecord

SignalRecord = PPGRecord


@dataclass(frozen=True)
class ProcessedSignal:
    record: SignalRecord
    fs: float
    values: np.ndarray
    amplitudes: np.ndarray
    valid: np.ndarray
    raw_flat: np.ndarray
    guarded: np.ndarray

    @property
    def time_s(self):
        return self.record.start_s + np.arange(len(self.values)) / self.fs


@dataclass(frozen=True)
class BeatResult:
    signal: ProcessedSignal
    detector: str
    pairs: np.ndarray
    midpoints: np.ndarray
    excluded: np.ndarray
    artifacts: np.ndarray
    diagnostics: dict

    def __post_init__(self):
        if (
            self.pairs.shape != (len(self.midpoints), 2)
            or self.excluded.shape != self.signal.values.shape
        ):
            raise ValueError("Inconsistent beat arrays")
        if (
            np.any(self.pairs < 0)
            or np.any(self.pairs >= len(self.excluded))
            or np.any(np.diff(self.peaks) <= 0)
        ):
            raise ValueError("Invalid or unordered peak indices")

    @property
    def peaks(self):
        return self.pairs[:, 1]

    @property
    def troughs(self):
        return self.pairs[:, 0]

    @property
    def peak_times(self):
        return self.signal.time_s[self.peaks]

    @property
    def trough_times(self):
        return self.signal.time_s[self.troughs]

    @property
    def peak_values(self):
        return self.signal.amplitudes[self.peaks]

    @property
    def trough_values(self):
        return self.signal.amplitudes[self.troughs]

    @property
    def valid(self):
        return ~self.excluded[self.midpoints]
