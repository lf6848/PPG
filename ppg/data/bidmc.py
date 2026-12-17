"""PPG输入和呼吸参考分别读取；模型接口不接收参考。"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.types import PPGRecord


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bidmc_ppg(data_root, record_id):
    root = Path(data_root)
    prefix = f"bidmc_{int(record_id):02d}"
    signal = root / f"{prefix}_Signals.csv"
    fixed = root / f"{prefix}_Fix.txt"
    frame = pd.read_csv(signal, skipinitialspace=True, usecols=lambda c: c in {"Time [s]", "PLETH"})
    match = re.search(
        r"Signals sampling frequency:\s*([\d.]+)", fixed.read_text(encoding="utf-8-sig")
    )
    if match is None:
        raise ValueError("No official signal sampling rate")
    fs = float(match[1])
    start = float(frame["Time [s]"].iloc[0])
    expected = start + np.arange(len(frame)) / fs
    if np.max(abs(frame["Time [s]"].to_numpy() - expected)) > 0.005001:
        raise ValueError("CSV time and official sampling rate disagree")
    return PPGRecord(
        prefix,
        frame.PLETH.to_numpy(float),
        fs,
        start,
        {"source_files": {signal.name: sha256(signal), fixed.name: sha256(fixed)}},
    )


@dataclass(frozen=True)
class BreathReference:
    record_id: str
    annotator_times: tuple[np.ndarray, ...]
    source: str
    sha256: str

    @property
    def non_increasing_counts(self):
        return tuple(int(np.count_nonzero(np.diff(t) <= 0)) for t in self.annotator_times)


def load_bidmc_reference(data_root, record):
    path = Path(data_root) / f"{record.record_id}_Breaths.csv"
    frame = pd.read_csv(path, skipinitialspace=True)
    times = tuple(
        (frame[c].dropna().to_numpy(float) - 1) / record.fs + record.start_s for c in frame
    )
    if len(times) != 2:
        raise ValueError("BIDMC evaluation expects two independent annotators")
    if any(not np.isfinite(t).all() for t in times):
        raise ValueError("Breath annotations must be finite")
    # 冻结评价协议按源文件行序取窗口首末标注。19号含一处逆序，不能在结构迁移时静默排序。
    return BreathReference(record.record_id, times, path.name, sha256(path))
