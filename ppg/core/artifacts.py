"""三个阶段分别保存，避免只保留最后一个呼吸率数值。"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def save_pipeline_result(result, folder):
    folder = Path(folder)
    for name in ("extraction", "estimation", "fusion"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    e = result.extraction
    rows = []
    for name, signal in e.signals.items():
        rows.append(
            pd.DataFrame(
                {
                    "channel": name,
                    "time_s": signal.time_s,
                    "value": signal.values,
                    "fs": signal.fs,
                    "unit": signal.unit,
                }
            )
        )
    pd.concat(rows, ignore_index=True).to_csv(folder / "extraction/signals.csv", index=False)
    pd.DataFrame(e.artifacts, columns=["start_s", "end_s"]).to_csv(
        folder / "extraction/artifacts.csv", index=False
    )
    for key, value in e.details.items():
        if isinstance(value, pd.DataFrame):
            if len(value):
                value.to_csv(folder / "extraction" / f"{key}.csv", index=False)
        elif isinstance(value, np.ndarray):
            columns = (
                ["onset_index", "peak_index"]
                if key == "pairs"
                else ["start_s", "end_s"]
                if key == "raw_flat_intervals"
                else None
            )
            pd.DataFrame(value, columns=columns).to_csv(
                folder / "extraction" / f"{key}.csv", index=False
            )
    write_json(
        folder / "extraction/metadata.json",
        {
            "method": e.extractor,
            "record_id": e.record_id,
            "start_s": e.start_s,
            "end_s": e.end_s,
            "artifact_margin_s": e.artifact_margin_s,
            "channels": {
                name: {
                    "fs": s.fs,
                    "unit": s.unit,
                    "artifact_intervals": s.artifact_intervals,
                    "artifact_margin_s": s.artifact_margin_s,
                }
                for name, s in e.signals.items()
            },
            "details": {
                k: v for k, v in e.details.items() if not isinstance(v, (pd.DataFrame, np.ndarray))
            },
        },
    )
    estimate = result.estimation
    if estimate.estimator == "burg":
        np.savez_compressed(
            folder / "estimation/sqi_inputs.npz",
            first_s=result.sqi.first_s,
            second_s=result.sqi.second_s,
            raw_s=result.sqi.raw_s,
            flat=result.sqi.flat,
        )
        pd.DataFrame(
            [dict(start_s=w.start_s, end_s=w.end_s, **w.sqi) for w in estimate.windows]
        ).to_csv(folder / "estimation/sqi.csv", index=False)
        fitted = [w for w in estimate.windows if w.ar is not None]
        if fitted:
            # 按窗末时间对齐。保存可重算全部幅度谱的分母，避免逐窗重复存储 54 张谱。
            np.savez_compressed(
                folder / "estimation/ar.npz",
                channels=np.asarray(estimate.channels),
                orders=fitted[0].ar.orders,
                frequencies_hz=fitted[0].ar.frequencies_hz,
                end_s=[w.end_s for w in fitted],
                coefficients=np.stack([w.ar.coefficients for w in fitted]),
                median_amplitude=np.stack([w.ar.median_amplitude for w in fitted]),
            )
        else:
            np.savez_compressed(folder / "estimation/ar.npz", end_s=np.empty(0))
    if estimate.windows and estimate.windows[0].spectra:
        channels = estimate.channels
        np.savez_compressed(
            folder / "estimation/spectra.npz",
            frequencies_hz=estimate.windows[0].spectra[channels[0]].frequencies_hz,
            channels=np.asarray(channels),
            end_s=np.array([w.end_s for w in estimate.windows]),
            power=np.array([[w.spectra[n].power for n in channels] for w in estimate.windows]),
        )
        pd.DataFrame(
            [
                dict(start_s=w.start_s, end_s=w.end_s, channel=n, **s.quality, **s.diagnostics)
                for w in estimate.windows
                for n, s in w.spectra.items()
            ]
        ).to_csv(folder / "estimation/quality.csv", index=False)
    pd.DataFrame(
        [
            dict(start_s=w.start_s, end_s=w.end_s, **w.rates, artifact=w.artifact)
            for w in estimate.windows
        ]
    ).to_csv(folder / "estimation/rates.csv", index=False)
    write_json(
        folder / "estimation/candidates.json",
        {
            "mode": estimate.mode,
            "method": estimate.estimator,
            "channels": estimate.channels,
            "windows": [
                {
                    "start_s": w.start_s,
                    "end_s": w.end_s,
                    "channel_artifacts": w.channel_artifacts,
                    "candidates": {
                        name: [asdict(c) for c in candidates]
                        for name, candidates in w.candidates.items()
                    },
                }
                for w in estimate.windows
            ],
        },
    )
    result.fusion.to_frame().to_csv(folder / "fusion/predictions.csv", index=False)
    write_json(
        folder / "fusion/decisions.json",
        {
            "method": result.fusion.fusion,
            "windows": [
                {"start_s": w.start_s, "end_s": w.end_s, "reason": w.reason, "details": w.details}
                for w in result.fusion.windows
            ],
        },
    )
