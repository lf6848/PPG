import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ppg import Pipeline, SignalRecord, load_config, run_pipeline
from ppg.beat_detection.recovery import recover_pulses
from ppg.core.export import save
from ppg.core.pipeline import PRESETS
from ppg.data.synthetic import demo
from ppg.estimation.fft import spectrum
from ppg.evaluation.comparison import compare
from ppg.preprocessing.flatline import raw_flat_intervals

# 仅初版 RR 方案共用 32 秒窗口和这组固定期望值。
INITIAL_RR = {
    "B",
    "F",
    "R",
    "FR",
    "C",
    "FC",
    "RC",
    "FRC",
    "S0",
    "SP",
    "SE",
    "SA",
    "SI",
    "ST",
    "SJ",
    "SQ",
    "MSPTD_RR",
}


class Lab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = demo()
        runner = Pipeline()
        cls.runs = {name: runner.run(cls.record, name) for name in sorted(PRESETS)}

    def test_hr(self):
        result = self.runs["HR"]
        b = result.beats
        self.assertEqual(b.signal.fs, 100)
        self.assertTrue(np.all((b.troughs <= b.midpoints) & (b.midpoints <= b.peaks)))
        self.assertEqual(len(result.hr), 97)
        self.assertTrue(result.hr.hr_bpm[~result.hr.allowed].isna().all())
        self.assertAlmostEqual(result.hr.hr_bpm.median(), 75, places=1)

    def test_all_presets(self):
        missing = (INITIAL_RR | {"HR"}) - self.runs.keys()
        self.assertFalse(missing, f"Missing original presets: {sorted(missing)}")
        for key, r in self.runs.items():
            if r.config["task"] == "hr":
                self.assertIsNotNone(r.hr, key)
                self.assertNotIn(key, INITIAL_RR)
                continue
            self.assertIsNotNone(r.fusion, key)
            f = r.fusion.to_frame()
            if key in INITIAL_RR:
                self.assertEqual(len(f), 65, key)
                self.assertAlmostEqual(f.rr_brpm.median(), 15, msg=key)
            self.assertTrue((f.rr_brpm.notna() == (f.rejection_reason == "accepted")).all(), key)

    def test_quality(self):
        s = self.runs["SQ"]
        selected = next(w for w in s.fusion.windows if w.reason == "accepted")
        self.assertAlmostEqual(sum(selected.details["weights"].values()), 1)
        q = s.estimation.windows[10].spectra["RIFV"].quality
        self.assertEqual(
            set(q),
            {"prominence", "concentration", "autocorrelation", "interval", "temporal", "jitter"},
        )
        self.assertTrue(all(0 <= v <= 1 for v in q.values()))

    def test_cache(self):
        p = Pipeline()
        a = p.run(self.record, "B")
        b = p.run(self.record, "C")
        c = p.run(self.record, "S0")
        d = p.run(self.record, "SQ")
        self.assertIs(a.beats, b.beats)
        self.assertTrue(c.trace["stages"]["fft"]["cached"])
        self.assertTrue(d.trace["stages"]["quality"]["cached"])
        self.assertIsNot(c.fusion, d.fusion)
        self.assertIsNot(a.beats, p.run(self.record, "R").beats)
        changed = SignalRecord("demo", self.record.values + 0.01, 125)
        self.assertFalse(p.run(changed, "B").trace["stages"]["fft"]["cached"])

    def test_single_channel(self):
        config = dict(load_config("B"), channels=["RIIV"], fusion="mean")
        r = run_pipeline(self.record, config)
        self.assertEqual(r.estimation.channels, ("RIIV",))
        self.assertEqual(r.fusion.to_frame().rr_brpm.median(), 15)

    def test_time_and_detector(self):
        shifted = run_pipeline(demo(start_s=10.5), "MSPTD_RR")
        self.assertEqual(shifted.estimation.windows[0].end_s, 42.5)
        self.assertEqual(shifted.beats.signal.fs, 100)
        np.testing.assert_allclose(shifted.beats.peak_times, 10.5 + shifted.beats.peaks / 100)
        np.testing.assert_array_equal(shifted.beats.pairs, self.runs["HR"].beats.pairs)

    def test_gap_mask(self):
        x = self.record.values.copy()
        x[5000:5251] = 0
        out = run_pipeline(SignalRecord("flat", x, 125), "F")
        self.assertFalse(out.beats.signal.valid[41 * 300])
        self.assertTrue(np.isnan(out.extraction.signals["RIIV"].values[41 * 4]))
        self.assertTrue(out.estimation.windows[20].artifact)
        self.assertTrue(np.isnan(out.fusion.windows[20].rr_brpm))
        self.assertEqual(len(raw_flat_intervals(np.zeros(25))), 0)
        self.assertEqual(len(raw_flat_intervals(np.zeros(26))), 1)

    def test_recovery_requires_evidence(self):
        x = np.zeros(1801)
        peaks = np.array([150, 450, 750, 1050, 1650])
        for i in [*peaks, 1350]:
            x[i - 60 : i + 1] = np.linspace(0, 1, 61)
            x[i + 1 : i + 240] = np.linspace(0.99, 0.01, 239)[: len(x[i + 1 : i + 240])]
        x[1290] = 0
        pairs = np.column_stack((peaks - 60, peaks))
        for rejected, blocked, count in [
            ([], None, 5),
            ([[1290, 1350]], None, 6),
            ([[1290, 1350]], [[4.0, 5.0]], 5),
        ]:
            new, _ = recover_pulses(x, pairs, rejected, blocked)
            self.assertEqual(len(new), count)

    def test_missing_spectrum(self):
        for x in (np.zeros(128), np.full(128, np.nan)):
            _, power, rr = spectrum(x, 4, 0.067, 1.08)
            self.assertTrue(np.isnan(rr) and np.isnan(power).all())

    def test_unusable_input(self):
        for name in ("HR", "B", "SQ"):
            r = run_pipeline(SignalRecord("flat", np.zeros(12001), 125), name)
            values = r.hr.hr_bpm if name == "HR" else r.fusion.to_frame().rr_brpm
            self.assertFalse(values.notna().any(), name)
        with self.assertRaises(ValueError):
            run_pipeline(self.record, dict(load_config("MSPTD_RR"), recovery=True))
        with self.assertRaises(ValueError):
            SignalRecord("bad", np.array([0, 1, np.nan]), 125)

    def test_serialization(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            save(self.runs["SQ"], path)
            q = pd.read_csv(path / "estimation/quality.csv")
            self.assertEqual(len(q), 65 * 3)
            self.assertEqual(
                len(
                    json.loads((path / "fusion/decisions.json").read_text(encoding="utf8"))[
                        "windows"
                    ]
                ),
                65,
            )
            save(self.runs["HR"], path / "hr")
            self.assertTrue((path / "hr/heart_rate.csv").is_file())

    def test_paired_evaluation(self):
        base = pd.DataFrame(
            {
                "start_s": [32, 33, 34],
                "end_s": [64, 65, 66],
                "rr_brpm": [np.nan, 17, 13],
                "reference_brpm": [15] * 3,
            }
        )
        alt = base.assign(rr_brpm=[16, 15, np.nan])
        report = compare(base, alt)
        self.assertEqual(report["common_base"]["rmse"], 2)
        self.assertEqual(report["common_other"]["rmse"], 0)
        self.assertEqual(report["gained"]["n"], 1)
        self.assertEqual(report["lost"]["n"], 1)
        with self.assertRaises(ValueError):
            compare(base, alt.iloc[::-1])
