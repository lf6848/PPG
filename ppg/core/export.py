from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..estimation.burg import GRID_SIZE, ORDERS
from ..quality.assess import SpectralQuality
from ..quality.pimentel import SQISettings
from .artifacts import save_pipeline_result, write_json
from .settings import CONFIG


def save(result, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    b = result.beats
    s = b.signal
    cfg = result.config
    write_json(folder / "config.json", cfg)
    defaults = asdict(CONFIG) if cfg["task"] == "rr" else {"grid_fs": 1, "window_s": 8}
    defaults.update(
        cfg.get("parameters", {})
        if cfg["task"] == "rr"
        else {k: cfg[k] for k in defaults if k in cfg}
    )
    if cfg.get("estimator") == "burg":
        defaults["sqi"] = asdict(SQISettings(**cfg.get("sqi", {})))
        defaults["ar"] = {"orders": ORDERS, "grid_size": GRID_SIZE, "response": "amplitude"}
        if "modulation_highpass_hz" in cfg:
            defaults["highpass"] = result.extraction.details["highpass"]
    if cfg.get("fusion") == "spectral":
        defaults["rqi"] = vars(
            SpectralQuality(
                defaults["window_s"],
                defaults["step_s"],
                defaults["lower_hz"],
                defaults["upper_hz"],
                **cfg.get("rqi", {}),
            )
        )
    write_json(
        folder / "run.json",
        dict(
            **result.trace,
            record_id=s.record.record_id,
            raw_fs=s.record.fs,
            start_s=s.record.start_s,
            wave_fs=s.fs,
            parameters=defaults,
        ),
    )
    np.savez_compressed(
        folder / "wave.npz",
        time_s=s.time_s,
        values=s.values,
        amplitudes=s.amplitudes,
        valid=s.valid,
        excluded=b.excluded,
        raw_flat_s=s.raw_flat + s.record.start_s,
    )
    pd.DataFrame(
        {
            "onset_index": b.troughs,
            "peak_index": b.peaks,
            "mid_index": b.midpoints,
            "onset_s": b.trough_times,
            "peak_s": b.peak_times,
            "mid_s": s.time_s[b.midpoints],
            "valid": b.valid,
            "onset_value": b.trough_values,
            "peak_value": b.peak_values,
        }
    ).to_csv(folder / "beats.csv", index=False)
    if "windows" in b.diagnostics:
        write_json(folder / "protocol.json", b.diagnostics["windows"])
    if result.hr is not None:
        result.hr.to_csv(folder / "heart_rate.csv", index=False)
    else:
        save_pipeline_result(result, folder)
