"""同一谱估计器下的等权与RQI加权；严格质量门控，不加SD筛选或频率先验。"""

import numpy as np

from ..core.types import FusedWindow, FusionResult
from .weights import combine_quality


class SpectralFusion:
    name = "spectral_fusion"

    def __init__(self, weight_mode="equal", lower_hz=0.067, upper_hz=1.08):
        self.weight_mode = weight_mode
        self.lower_hz = float(lower_hz)
        self.upper_hz = float(upper_hz)
        combine_quality(
            {
                "prominence": 1.0,
                "concentration": 1.0,
                "autocorrelation": 1.0,
                "interval": 1.0,
                "temporal": 1.0,
                "jitter": 1.0,
            },
            weight_mode,
        )

    def fuse(self, estimated):
        if estimated.mode != "spectra":
            raise ValueError("spectral_fusion requires full spectra")
        windows = []
        for w in estimated.windows:
            channels = estimated.channels
            if not channels or set(w.spectra) != set(channels):
                raise ValueError("Missing spectral channel")
            first = w.spectra[channels[0]].frequencies_hz
            band = (first >= self.lower_hz) & (first <= self.upper_hz)
            if not band.any():
                raise ValueError("Empty fusion frequency band")
            normalized = []
            weights = []
            energies = []
            for name in channels:
                s = w.spectra[name]
                if not np.array_equal(s.frequencies_hz, first):
                    raise ValueError("Fusion requires equal frequency grids")
                p = s.power[band]
                energy = float(np.sum(p))
                energies.append(energy)
                normalized.append(
                    p / energy if np.isfinite(p).all() and energy > 0 else np.full_like(p, np.nan)
                )
                q = combine_quality(s.quality, self.weight_mode)
                if not np.isfinite(q) or not 0 <= q <= 1:
                    raise ValueError("RQI weights must lie in [0,1]")
                weights.append(q)
            weights = np.asarray(weights)
            normalized = np.asarray(normalized)
            valid = np.isfinite(normalized).all()
            reason = (
                "invalid_spectrum"
                if not valid
                else "zero_total_quality"
                if weights.sum() <= 0
                else "signal_artifact"
                if w.artifact
                else "accepted"
            )
            fused = np.full(int(band.sum()), np.nan)
            rr = np.nan
            confidence = 0.0
            wn = np.zeros_like(weights)
            if valid and weights.sum() > 0:
                wn = weights / weights.sum()
                fused = wn @ normalized
                k = int(np.argmax(fused))
                rr = float(first[band][k] * 60)
                neighborhood = np.abs(np.arange(len(fused)) - k) <= 1
                confidence = float(fused[neighborhood].sum())
            raw = np.asarray(list(w.rates.values()), float)
            windows.append(
                FusedWindow(
                    w.start_s,
                    w.end_s,
                    dict(w.rates),
                    dict(w.rates),
                    float(np.mean(raw)),
                    float(np.std(raw, ddof=1)) if len(raw) > 1 else np.nan,
                    rr if reason == "accepted" else np.nan,
                    w.artifact,
                    reason,
                    {
                        "weight_mode": self.weight_mode,
                        "weights": dict(zip(channels, wn.tolist())),
                        "raw_quality": dict(zip(channels, weights.tolist())),
                        "band_energy": dict(zip(channels, energies)),
                        "frequencies_hz": first[band].tolist(),
                        "fused_power": fused.tolist(),
                        "candidate_rr_brpm": rr,
                        "confidence": confidence,
                    },
                )
            )
        return FusionResult(estimated.record_id, tuple(windows), self.name)
