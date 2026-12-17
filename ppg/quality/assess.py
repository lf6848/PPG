"""完整FFT谱与六类RQI；不读取参考，不在此融合通道。"""

import numpy as np

from ..core.types import EstimationResult, RespiratorySpectrum, WindowEstimate
from ..core.windowing import iter_windows
from ..estimation.fft import spectrum
from ..extraction.berger import berger_period
from .indices import interval_anomalies, spectral_quality, temporal_quality


class SpectralQuality:
    name = "fft_spectrum"
    mode = "spectra"

    def __init__(
        self,
        window_s=32,
        step_s=1,
        lower_hz=0.067,
        upper_hz=1.08,
        half_width_bins=1,
        temporal_history=5,
        temporal_scale_brpm=3.75,
        jitter_s=1 / 300,
        jitter_repeats=8,
        jitter_seed=20261211,
    ):
        self.window_s = float(window_s)
        self.step_s = float(step_s)
        self.lower_hz = float(lower_hz)
        self.upper_hz = float(upper_hz)
        self.half_width_bins = int(half_width_bins)
        self.temporal_history = int(temporal_history)
        self.temporal_scale_brpm = float(temporal_scale_brpm)
        self.jitter_s = float(jitter_s)
        self.jitter_repeats = int(jitter_repeats)
        self.jitter_seed = int(jitter_seed)
        if (
            not 0 < self.lower_hz < self.upper_hz
            or self.half_width_bins < 0
            or self.temporal_history < 1
            or self.temporal_scale_brpm <= 0
        ):
            raise ValueError("Invalid spectral quality settings")
        if self.jitter_s < 0 or self.jitter_repeats < 1:
            raise ValueError("Invalid jitter settings")

    def assess(self, extracted, estimated):
        names = tuple(extracted.signals)
        histories = {n: [] for n in names}
        pairs = extracted.details.get("pairs")
        peak_times = None
        jittered = []
        if pairs is not None and len(pairs) >= 2:
            peak_times = (
                np.asarray(pairs)[:, 1] / float(extracted.details["wave_fs"]) + extracted.start_s
            )
            a, b, bad_ibi = interval_anomalies(peak_times)
            if "RIFV" in names:
                rng = np.random.default_rng(self.jitter_seed)
                grid = extracted.signals["RIFV"].time_s
                for _ in range(self.jitter_repeats):
                    changed = peak_times + rng.uniform(
                        -self.jitter_s, self.jitter_s, len(peak_times)
                    )
                    if np.any(np.diff(changed) <= 0):
                        raise ValueError("Jitter would invert beat order")
                    jittered.append(berger_period(changed, grid, extracted.signals["RIFV"].fs))
        windows = []
        for w, (start, end, values, bad) in zip(
            estimated.windows, iter_windows(extracted, self.window_s, self.step_s), strict=True
        ):
            if (w.start_s, w.end_s) != (start, end):
                raise ValueError("Window mismatch")
            rates = {}
            spectra = {}
            for name, y in values.items():
                fs = extracted.signals[name].fs
                f, p, rate = w.spectra[name].frequencies_hz, w.spectra[name].power, w.rates[name]
                rates[name] = rate
                q = spectral_quality(
                    y, fs, f, p, self.lower_hz, self.upper_hz, self.half_width_bins
                )
                history = [
                    r
                    for e, r in histories[name]
                    if end - self.temporal_history * self.step_s - 1e-9 <= e < end
                ]
                q["temporal"] = temporal_quality(rate, history, self.temporal_scale_brpm)
                if np.isfinite(rate) and not bad[name]:
                    histories[name].append((end, rate))
                diag = {
                    "temporal_past_count": len(history),
                    "interval_applicable": False,
                    "jitter_applicable": False,
                }
                # 无IBI元数据时不伪造“完美”RIFV；其SQ复合权重为0并在诊断中明确标记。
                q["interval"] = 1.0 if name != "RIFV" else 0.0
                q["jitter"] = 1.0 if name != "RIFV" else 0.0
                if name == "RIFV" and peak_times is not None:
                    use = (b > start) & (a < end)
                    fraction = float(bad_ibi[use].mean()) if use.any() else 1.0
                    q["interval"] = 1 - fraction
                    diag.update(
                        interval_applicable=True,
                        interval_count=int(use.sum()),
                        interval_abnormal_fraction=fraction,
                    )
                    mask = (extracted.signals[name].time_s >= start) & (
                        extracted.signals[name].time_s < end
                    )
                    perturbed = np.asarray(
                        [spectrum(v[mask], fs, self.lower_hz, self.upper_hz)[2] for v in jittered]
                    )
                    if np.isfinite(rate) and np.isfinite(perturbed).all():
                        delta = np.abs(perturbed - rate)
                        q["jitter"] = float(np.exp(-delta.mean() / (60 / self.window_s)))
                        diag.update(
                            jitter_applicable=True,
                            jitter_rates_brpm=perturbed.tolist(),
                            jitter_shift_mean_brpm=float(delta.mean()),
                            jitter_flip_fraction=float(np.mean(delta > 1e-9)),
                        )
                spectra[name] = RespiratorySpectrum(f, p, q, diag)
            windows.append(
                WindowEstimate(start, end, rates, w.candidates, any(bad.values()), bad, spectra)
            )
        return EstimationResult(
            extracted.record_id, names, estimated.mode, tuple(windows), estimated.estimator
        )
