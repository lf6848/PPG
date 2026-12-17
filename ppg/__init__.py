"""Modular PPG algorithms."""

from .core.beats import BeatResult, ProcessedSignal, SignalRecord
from .core.pipeline import Pipeline, load_config, run_pipeline

__all__ = [
    "BeatResult",
    "Pipeline",
    "ProcessedSignal",
    "SignalRecord",
    "load_config",
    "run_pipeline",
]
