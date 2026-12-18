"""三阶段契约；这里不包含呼吸真值、评价标签或数据集文件读取。"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


def intervals_array(value):
    result = np.asarray(value, float).reshape(-1, 2)
    if len(result) and (not np.isfinite(result).all() or np.any(result[:, 1] < result[:, 0])):
        raise ValueError("Quality intervals must be finite and ordered")
    return result


@dataclass(frozen=True)
class PPGRecord:
    record_id: str
    values: np.ndarray
    fs: float
    start_s: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        x = np.asarray(self.values, float)
        if (
            x.ndim != 1
            or len(x) < 3
            or not np.isfinite(x).all()
            or not np.isfinite(self.fs)
            or self.fs <= 0
        ):
            raise ValueError("PPG must be a finite 1D array with positive sampling rate")
        if not np.isfinite(self.start_s):
            raise ValueError("Invalid record start time")
        object.__setattr__(self, "values", x)

    @property
    def time_s(self):
        return self.start_s + np.arange(len(self.values)) / self.fs

    @property
    def end_s(self):
        return self.start_s + (len(self.values) - 1) / self.fs


@dataclass(frozen=True)
class RespiratorySignal:
    time_s: np.ndarray
    values: np.ndarray
    fs: float | None
    unit: str = "arbitrary"
    artifact_intervals: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    artifact_margin_s: float = 0.0

    def __post_init__(self):
        t = np.asarray(self.time_s, float)
        y = np.asarray(self.values, float)
        if t.ndim != 1 or y.shape != t.shape or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError(
                "Each respiratory signal requires matching values and increasing times"
            )
        if np.isinf(y).any():
            raise ValueError("Respiratory values may be missing (NaN), but not infinite")
        if self.fs is not None and (
            self.fs <= 0
            or (len(t) > 1 and not np.allclose(np.diff(t), 1 / self.fs, rtol=0, atol=1e-8))
        ):
            raise ValueError("Declared uniform sampling rate disagrees with time grid")
        object.__setattr__(self, "time_s", t)
        object.__setattr__(self, "values", y)
        object.__setattr__(self, "artifact_intervals", intervals_array(self.artifact_intervals))


@dataclass(frozen=True)
class ExtractionResult:
    record_id: str
    start_s: float
    end_s: float
    signals: Mapping[str, RespiratorySignal]
    extractor: str
    artifacts: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    artifact_margin_s: float = 0.0
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.signals:
            raise ValueError("Extraction must supply at least one respiratory signal")
        if self.end_s <= self.start_s:
            raise ValueError("Extraction has an invalid observation span")
        object.__setattr__(self, "artifacts", intervals_array(self.artifacts))


@dataclass(frozen=True)
class RateCandidate:
    rate_brpm: float
    confidence: float
    frequency_bin: int
    relative_power: float
    relative_prominence: float


@dataclass(frozen=True)
class RespiratorySpectrum:
    frequencies_hz: np.ndarray
    power: np.ndarray
    quality: Mapping[str, float] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        f = np.asarray(self.frequencies_hz, float)
        p = np.asarray(self.power, float)
        if (
            f.ndim != 1
            or f.shape != p.shape
            or not len(f)
            or not np.isfinite(f).all()
            or np.any(np.diff(f) <= 0)
        ):
            raise ValueError(
                "Spectrum requires a finite increasing frequency grid and matching power"
            )
        if np.any(p[np.isfinite(p)] < 0) or np.isinf(p).any():
            raise ValueError("Invalid spectrum power")
        if not (np.isfinite(p).all() or np.isnan(p).all()):
            raise ValueError("Power must be finite or wholly missing")
        object.__setattr__(self, "frequencies_hz", f)
        object.__setattr__(self, "power", p)


@dataclass(frozen=True)
class ARModels:
    """通路 × 阶数 × 系数，分母首项为 1。幅度谱末轴为频率。"""

    orders: np.ndarray
    frequencies_hz: np.ndarray
    coefficients: np.ndarray
    amplitude: np.ndarray

    @property
    def median_amplitude(self):
        return np.median(self.amplitude, axis=(0, 1))


@dataclass(frozen=True)
class WindowEstimate:
    start_s: float
    end_s: float
    rates: Mapping[str, float]
    candidates: Mapping[str, tuple[RateCandidate, ...]]
    artifact: bool
    channel_artifacts: Mapping[str, bool]
    spectra: Mapping[str, RespiratorySpectrum] = field(default_factory=dict)
    ar: ARModels | None = None
    sqi: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class EstimationResult:
    record_id: str
    channels: tuple[str, ...]
    mode: str
    windows: tuple[WindowEstimate, ...]
    estimator: str


@dataclass(frozen=True)
class FusedWindow:
    start_s: float
    end_s: float
    selected_rates: Mapping[str, float]
    highest_rates: Mapping[str, float]
    raw_mean_brpm: float
    sd_brpm: float
    rr_brpm: float
    artifact: bool
    reason: str
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FusionResult:
    record_id: str
    windows: tuple[FusedWindow, ...]
    fusion: str

    def to_frame(self):
        rows = [
            dict(
                start_s=w.start_s,
                end_s=w.end_s,
                **w.selected_rates,
                **{f"highest_{k}": v for k, v in w.highest_rates.items()},
                artifact=w.artifact,
                raw_mean_brpm=w.raw_mean_brpm,
                sd_brpm=w.sd_brpm,
                rr_brpm=w.rr_brpm,
                rejection_reason=w.reason,
            )
            for w in self.windows
        ]
        return (
            pd.DataFrame(rows)
            if rows
            else pd.DataFrame(
                columns=[
                    "start_s",
                    "end_s",
                    "artifact",
                    "raw_mean_brpm",
                    "sd_brpm",
                    "rr_brpm",
                    "rejection_reason",
                ]
            )
        )

    def as_legacy_frame(self):
        if self.fusion not in {"smart_fusion", "candidate_consensus"}:
            raise ValueError("Historical SmartFusion column is only valid for compatible fusers")
        frame = self.to_frame()
        frame["Fusion"] = frame.raw_mean_brpm
        frame["SmartFusion"] = frame.rr_brpm
        return frame
