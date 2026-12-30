import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from ppg import Pipeline, load_config
from ppg.core.export import save
from ppg.core.types import ExtractionResult, RespiratorySignal
from ppg.data.synthetic import demo
from ppg.preprocessing.highpass import highpass_modulation
from tools.compare_ar_highpass import paired_metrics, summarize


def features(y, fs=4):
    t = np.arange(len(y)) / fs
    s = RespiratorySignal(t, y, fs, "s")
    return ExtractionResult("unit", 0, t[-1], {"RIFV": s}, "test")


class Highpass(unittest.TestCase):
    def test_gain_and_phase(self):
        # 4 次/分钟处单次幅度为 1/sqrt(2)，双向滤波后为 1/2。
        t = np.arange(2400) / 4
        y = np.sin(2 * np.pi * t * 4 / 60)
        out = highpass_modulation(features(y), 4 / 60).signals["RIFV"]
        np.testing.assert_allclose(out.values[300:-300], y[300:-300] / 2, atol=1e-8)

    def test_gaps_short_and_constant(self):
        pulse = np.arange(10.0) ** 2
        y = np.r_[np.nan, np.arange(9), np.nan, pulse, np.nan, np.ones(32), np.nan]
        original = features(y)
        out = highpass_modulation(original, 4 / 60).signals["RIFV"].values
        sos = butter(2, 4 / 60, btype="highpass", fs=4, output="sos")
        expected = y.copy()
        expected[11:21] = sosfiltfilt(sos, pulse)
        expected[22:-1] = 0
        np.testing.assert_allclose(out, expected)
        np.testing.assert_array_equal(original.signals["RIFV"].values, y)
        self.assertFalse(np.shares_memory(out, y))
        with self.assertRaises(ValueError):
            highpass_modulation(features(pulse, 2), 4 / 60)

    def test_settings(self):
        lab = Pipeline()
        for name, freq in [
            ("B", 4 / 60),
            ("HR", 4 / 60),
            ("Pimentel32", 0),
            ("Pimentel32", 2),
            ("Pimentel32", True),
            ("Pimentel32", None),
            ("Pimentel32", "4"),
        ]:
            with self.subTest(name=name, freq=freq), self.assertRaises(ValueError):
                lab.run(demo(), dict(load_config(name), modulation_highpass_hz=freq))

    def test_isolation_and_export(self):
        lab = Pipeline()
        record = demo(start_s=0.125)
        for name in ("Pimentel32Local", "Pimentel64Local"):
            base = lab.run(record, name)
            hp = lab.run(record, name + "HP")
            self.assertEqual(
                hp.config, dict(base.config, id=name + "HP", modulation_highpass_hz=4 / 60)
            )
            self.assertIs(hp.beats, base.beats)
            self.assertIs(hp.sqi, base.sqi)
            self.assertIsNot(hp.estimation, base.estimation)
            self.assertIs(lab.run(record, name).estimation, base.estimation)
            self.assertIs(lab.run(record, hp.config).estimation, hp.estimation)
            changed = lab.run(record, dict(hp.config, modulation_highpass_hz=0.1))
            self.assertFalse(changed.trace["stages"]["modulation_highpass"]["cached"])
            self.assertIsNot(changed.estimation, hp.estimation)
            self.assertEqual(hp.fusion.fusion, "ar_local")
            self.assertEqual(hp.fusion.to_frame().rr_brpm.median(), 15)
            with TemporaryDirectory() as folder:
                save(hp, folder)
                path = Path(folder)
                meta = json.loads((path / "run.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["parameters"]["highpass"]["cutoff_hz"], 4 / 60)
                raw = pd.read_csv(path / "extraction/unfiltered.csv")
                for ch, s in base.extraction.signals.items():
                    np.testing.assert_allclose(raw[ch], s.values)
                    np.testing.assert_array_equal(raw.time_s, s.time_s)
                    self.assertFalse(
                        np.allclose(s.values, hp.extraction.signals[ch].values, equal_nan=True)
                    )


class PairedComparison(unittest.TestCase):
    def test_low_frequency_and_coverage(self):
        a = pd.DataFrame(
            {
                "start_s": np.arange(8),
                "end_s": np.arange(8) + 32,
                "reference_brpm": [17, 20, 7, 22, 15, 17, 12, np.nan],
                "rr_brpm": [4, 6, 6, 20, np.nan, 5, 7, 4],
            }
        )
        b = a.assign(rr_brpm=[15, 8, 6, 7, 5, np.nan, 10, 4])
        result = paired_metrics(a, b, 0)
        self.assertEqual((result["common"], result["lost"], result["gained"]), (5, 1, 1))
        self.assertEqual(result["local_low_error"], 2)
        self.assertEqual(result["local_interior_error"], 1)
        self.assertEqual(result["hp_low_error"], 2)
        self.assertEqual(result["persistent"], 1)
        self.assertEqual(result["introduced"], 1)
        self.assertEqual(result["corrected_2"], 1)
        self.assertEqual(result["reference_below_10"], 1)
        empty = paired_metrics(a, b, 64)
        summary = summarize(pd.DataFrame([result, empty]))
        self.assertEqual(summary["records"], 2)
        self.assertEqual(summary["hp_mae_n"], 1)
        self.assertEqual(summary["hp_mae_median"], result["hp_mae"])
        with self.assertRaises(ValueError):
            paired_metrics(a, b.assign(start_s=b.start_s + 1), 0)
