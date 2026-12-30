"""预测入口。每个 Pipeline 对象仅缓存最近一条记录的各阶段结果。"""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

from ..beat_detection.detect import detect, msptd_peak_times
from ..estimation import burg
from ..estimation.fft import estimate, select_candidates
from ..estimation.hr import estimate_hr
from ..extraction.modulation import CHANNELS, extract
from ..fusion.ar_median import ARMedianFusion
from ..fusion.candidate_consensus import CandidateConsensusFusion
from ..fusion.mean import MeanFusion
from ..fusion.smart_fusion import SmartFusion
from ..fusion.spectral import SpectralFusion
from ..preprocessing.highpass import highpass_modulation, validate_cutoff
from ..preprocessing.protocols import prepare
from ..quality.assess import SpectralQuality
from ..quality.pimentel import SQISettings, WindowSQI
from .beats import BeatResult
from .settings import CONFIG
from .types import EstimationResult, ExtractionResult, FusionResult

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {p.stem: p for p in (ROOT / "configs").glob("*/*.json")}
MODES = {
    "mean": "point",
    "smart": "point",
    "candidates": "candidates",
    "spectral": "spectra",
    "ar_median": "ar",
    "ar_local": "ar",
}


def load_config(source):
    if isinstance(source, dict):
        return json.loads(json.dumps(source, allow_nan=False))
    path = PRESETS.get(str(source), Path(source))
    return json.loads(path.read_text(encoding="utf-8-sig"))


@dataclass(frozen=True)
class Result:
    config: dict
    beats: BeatResult
    trace: dict
    extraction: ExtractionResult | None = None
    estimation: EstimationResult | None = None
    fusion: FusionResult | None = None
    hr: pd.DataFrame | None = None
    sqi: WindowSQI | None = None


def fingerprint(record):
    digest = hashlib.sha256(np.ascontiguousarray(record.values).tobytes())
    digest.update(repr((record.fs, record.start_s, record.record_id, record.metadata)).encode())
    return digest.hexdigest()


def code_digest():
    h = hashlib.sha256()
    for path in sorted(ROOT.rglob("*.py")):
        h.update(path.relative_to(ROOT).as_posix().encode())
        h.update(path.read_bytes())
    h.update(repr((np.__version__, scipy.__version__, pd.__version__)).encode())
    return h.hexdigest()


def build_fuser(method, weight, cfg):
    if method in ("ar_median", "ar_local"):
        return ARMedianFusion(local=method == "ar_local")
    if method == "spectral":
        return SpectralFusion(weight, cfg.lower_hz, cfg.upper_hz)
    if method == "mean":
        return MeanFusion()
    return {"smart": SmartFusion, "candidates": CandidateConsensusFusion}[method](
        cfg.fusion_sd_limit_brpm
    )


class Pipeline:
    def __init__(self):
        self.cache = {}
        self.record_key = None
        self.version = code_digest()

    def run(self, record, config):
        c = load_config(config)
        task, det = c["task"], c["detector"]
        estimator = c.get("estimator", "fft")
        allowed = {"id", "task", "detector"}
        if task == "hr":
            allowed.update(("grid_fs", "window_s"))
            if det != "msptd":
                raise ValueError("HR profile expects MSPTD")
        elif task == "rr":
            allowed.update(
                (
                    "channels",
                    "flat",
                    "recovery",
                    "fusion",
                    "weight",
                    "rqi",
                    "parameters",
                    "estimator",
                )
            )
            if c["fusion"] not in MODES:
                raise ValueError("Unsupported fusion method")
            if estimator not in ("fft", "burg") or (estimator == "burg") != (
                MODES[c["fusion"]] == "ar"
            ):
                raise ValueError("Use burg with ar_median or ar_local, or fft with an FFT fuser")
            if estimator == "burg":
                allowed.update(("sqi", "modulation_highpass_hz"))
                if "modulation_highpass_hz" in c:
                    validate_cutoff(c["modulation_highpass_hz"])
                if det != "ims" or c.get("flat") or c.get("recovery"):
                    raise ValueError("Burg profile expects IMS without F/R and MSPTD for SQI")
                options = c.get("sqi", {})
                if not isinstance(options, dict) or options.keys() - asdict(SQISettings()).keys():
                    raise ValueError("Expected known SQI settings")
                settings = SQISettings(**options)
            if c["fusion"] != "spectral" and ("weight" in c or "rqi" in c):
                raise ValueError("Select spectral fusion for RQI")
        else:
            raise ValueError("Expected task hr or rr")
        if set(c) - allowed:
            raise ValueError(f"Unknown config keys {set(c) - allowed}")
        flat, recovery = c.get("flat", False), c.get("recovery", False)
        if type(flat) != bool or type(recovery) != bool:
            raise ValueError("F/R switches must be boolean")
        if det == "msptd" and (flat or recovery):
            raise ValueError("F/R are IMS-specific")
        cfg = replace(CONFIG, **c.get("parameters", {}))
        if (
            not all(np.isfinite(v) for v in asdict(cfg).values())
            or not 0 < cfg.lower_hz < cfg.upper_hz <= cfg.trend_fs / 2
        ):
            raise ValueError("Invalid spectral or processing parameters")
        if cfg.candidate_count < 1 or cfg.fusion_sd_limit_brpm < 0:
            raise ValueError("Invalid candidate or SD settings")
        rec = fingerprint(record)
        if rec != self.record_key:
            self.cache.clear()
            self.record_key = rec
        trace = {"record_sha256": rec, "code_sha256": self.version, "stages": {}}
        key = (rec, self.version)

        def stage(name, params, fn):
            nonlocal key
            key = (*key, name, json.dumps(params, sort_keys=True, allow_nan=False))
            t = perf_counter()
            hit = key in self.cache
            if not hit:
                self.cache[key] = fn()
            trace["stages"][name] = {"cached": hit, "seconds": perf_counter() - t}
            return self.cache[key]

        use_ar = estimator == "burg"
        if use_ar:
            if cfg.flat_min_endpoint_duration_s <= 0:
                raise ValueError("Expected positive flat duration")
            has_window = record.end_s - record.start_s + 1e-9 >= cfg.window_s
            second_s = stage(
                "sqi_msptd",
                has_window,
                lambda: msptd_peak_times(record) if has_window else np.empty(0),
            )
        signal = stage(
            "preprocessing", (det, flat, asdict(cfg)), lambda: prepare(record, det, flat, cfg)
        )
        beats = stage("beat_detection", recovery, lambda: detect(signal, det, recovery, cfg))
        if task == "hr":
            args = (c.get("window_s", 8), c.get("grid_fs", 1))
            hr = stage("hr", args, lambda: estimate_hr(beats, *args))
            return Result(c, beats, trace, hr=hr)
        channels = tuple(c.get("channels", CHANNELS))
        if not channels or len(set(channels)) != len(channels) or set(channels) - CHANNELS.keys():
            raise ValueError("Expected known, unique modulation channels")
        if use_ar and set(channels) != {"RIIV", "RIAV", "RIFV"}:
            raise ValueError("Pimentel requires RIIV, RIAV and RIFV")
        features = stage(
            "extraction",
            (channels, estimator),
            lambda: extract(beats, channels, cfg, pimentel=use_ar),
        )
        method = c["fusion"]
        mode = MODES[method]
        score_window = None
        if use_ar:
            score_window = stage(
                "sqi", asdict(settings), lambda: WindowSQI.prepare(beats, second_s, cfg, settings)
            )
            if "modulation_highpass_hz" in c:
                cutoff = c["modulation_highpass_hz"]
                raw = features
                features = stage(
                    "modulation_highpass", cutoff, lambda: highpass_modulation(raw, cutoff)
                )
            estimated = stage("burg", None, lambda: burg.estimate(features, cfg, score_window))
        else:
            raw = stage("fft", None, lambda: estimate(features, cfg))
            if mode == "candidates":
                estimated = stage("candidates", None, lambda: select_candidates(raw, cfg))
            elif mode == "point":
                estimated = replace(raw, mode="point")
            else:
                quality = SpectralQuality(
                    cfg.window_s, cfg.step_s, cfg.lower_hz, cfg.upper_hz, **c.get("rqi", {})
                )
                estimated = stage(
                    "quality", c.get("rqi", {}), lambda: quality.assess(features, raw)
                )
        fuser = build_fuser(method, c.get("weight", "equal"), cfg)
        fused = stage("fusion", (method, c.get("weight")), lambda: fuser.fuse(estimated))
        return Result(c, beats, trace, features, estimated, fused, sqi=score_window)


def run_pipeline(record, config):
    return Pipeline().run(record, config)
