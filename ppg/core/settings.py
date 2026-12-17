# SPDX-License-Identifier: GPL-3.0-or-later
from dataclasses import dataclass


@dataclass(frozen=True)
class ImprovementConfig:
    raw_fs: int = 125
    wave_fs: int = 300
    trend_fs: int = 4
    window_s: int = 32
    step_s: int = 1
    flat_min_endpoint_duration_s: float = 0.2
    resample_filter_half_support_s: float = 0.08  # 默认resample_poly: 10*12/(125*12)
    artifact_feature_margin_s: float = 2.65  # 沿用基线，不实施方案4
    gap_ratio_min: float = 1.6
    gap_ratio_max: float = 2.4
    split_ratio_min: float = 0.65
    split_ratio_max: float = 1.35
    local_history_beats: int = 8
    recovery_amp_ratio_min: float = 0.35
    recovery_amp_ratio_max: float = 1.8
    recovery_rise_monotone_fraction: float = 0.75
    recovery_ambiguity_margin: float = 0.10
    candidate_count: int = 3
    candidate_prominence_fraction: float = 0.05
    candidate_distance_bins: int = 2
    lower_hz: float = 0.067
    upper_hz: float = 1.08
    fusion_sd_limit_brpm: float = 4.0


CONFIG = ImprovementConfig()
