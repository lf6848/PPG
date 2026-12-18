import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.signal import freqz

from ppg import Pipeline, SignalRecord, load_config, run_pipeline
from ppg.core.export import save
from ppg.data.synthetic import demo
from ppg.estimation.burg import burg_coefficients, standardize
from ppg.fusion.ar_median import ARMedianFusion
from ppg.quality.pimentel import SQISettings, flat_mask, score


class Algorithms(unittest.TestCase):
    def test_burg_recursion(self):
        x = np.array([1, 2, -3, 0, 1, -1])
        # 一阶反射系数 1/3，二阶前后向残差乘 3 后分别为
        # [-7,-3,3,-2] 和 [5,3,-9,1]，得到第二个反射系数 146/187。
        expected = [[1, 1 / 3, 0], [1, 111 / 187, 146 / 187]]
        np.testing.assert_allclose(burg_coefficients(x, 2), expected)
        z = standardize(3 * x + 8)
        self.assertAlmostEqual(z.mean(), 0)
        self.assertAlmostEqual(z.std(), 1)
        np.testing.assert_allclose(burg_coefficients(z, 2), expected)
        for invalid in (np.ones(40), [np.nan, 1, 2]):
            self.assertIsNone(standardize(invalid))
            with self.assertRaises(ValueError):
                burg_coefficients(invalid, 2)
        with self.assertRaises(ValueError):
            burg_coefficients(x, len(x))

    def test_sqi(self):
        flat = np.arange(100) < 10
        equal = score([0.1, 1], [0.25, 1.15], flat)
        self.assertTrue(equal["passed"])
        self.assertEqual(equal["sqi"], 0.9)
        self.assertEqual(score([0, 0.1], [0.08], flat)["matches"], 1)
        self.assertEqual(score([0], [0.15001], flat)["matches"], 0)
        self.assertFalse(score([], [], flat)["passed"])
        first = np.arange(40)
        second = np.r_[first[:38], 50, 51]
        self.assertAlmostEqual(score(first, second, np.arange(100) < 4)["sqi"], 0.912)
        self.assertFalse(score(first, second, np.arange(100) < 6)["passed"])
        with self.assertRaises(ValueError):
            score([2, 1], [], flat)
        with self.assertRaises(ValueError):
            SQISettings(threshold=1.01)

    def test_flat_duration_and_hysteresis(self):
        x = np.r_[np.arange(50), np.zeros(25), np.arange(1, 51), np.zeros(26)]
        x[-5] = 0.001
        np.testing.assert_array_equal(
            flat_mask(x, 125, 0.005, 0.2), np.arange(len(x)) >= len(x) - 26
        )

    def test_origin_and_cache(self):
        runner = Pipeline()
        record = demo(seconds=40, start_s=0.1)
        self.assertEqual(len(runner.run(record, "Pimentel64").fusion.windows), 0)
        for name in ("B", "Pimentel32"):
            result = runner.run(record, name)
            self.assertEqual(result.estimation.windows[0].start_s, 0.1)
        self.assertEqual(result.estimation.windows[0].sqi["samples"], 4000)
        self.assertEqual(result.fusion.windows[1].reason, "accepted")
        cfg = load_config("Pimentel32")
        cfg["sqi"]["tolerance_s"] = 0
        alt = runner.run(record, cfg)
        self.assertTrue(alt.trace["stages"]["sqi_msptd"]["cached"])
        self.assertFalse(alt.trace["stages"]["burg"]["cached"])
        self.assertTrue(runner.run(record, cfg).trace["stages"]["burg"]["cached"])

    def test_invalid_configuration_and_flat(self):
        for change in (
            {"estimator": "fft"},
            {"fusion": "smart"},
            {"flat": True},
            {"rqi": {}},
            {"sqi": {"unknown": 0}},
        ):
            with self.assertRaises(ValueError):
                run_pipeline(demo(), dict(load_config("Pimentel32"), **change))
        r = run_pipeline(SignalRecord("flat", np.zeros(4001), 125), "Pimentel32")
        self.assertEqual(r.fusion.windows[0].reason, "low_sqi")
        self.assertIsNone(r.estimation.windows[0].ar)
        self.assertTrue(np.isnan(r.fusion.windows[0].rr_brpm))


class Pimentel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runner = Pipeline()
        cls.a = runner.run(demo(), "Pimentel32")
        cls.b = runner.run(demo(), "Pimentel64")

    def test_linear_rifv(self):
        t = self.a.beats.peak_times
        signal = self.a.extraction.signals["RIFV"]
        self.assertEqual(signal.fs, 4)
        expected = np.interp(signal.time_s, t[:-1], np.diff(t), left=np.nan, right=np.nan)
        np.testing.assert_allclose(signal.values, expected)
        self.assertTrue(np.isnan(signal.values[[0, -1]]).all())

    def test_windows_and_response(self):
        for r, n, step in ((self.a, 22, 3), (self.b, 6, 6)):
            frame = r.fusion.to_frame()
            self.assertEqual(len(frame), n)
            self.assertEqual(frame.rr_brpm.count(), n - 1)
            self.assertEqual(frame.rr_brpm.median(), 15)
            np.testing.assert_array_equal(np.diff(frame.end_s), step)
            ar = r.estimation.windows[1].ar
            self.assertEqual(ar.amplitude.shape, (3, 18, 611))
            np.testing.assert_array_equal(ar.orders, np.arange(2, 20))
            np.testing.assert_array_equal(ar.frequencies_hz[[0, -1]], [4 / 60, 65 / 60])
            _, h = freqz([1], ar.coefficients[0, 0, :3], worN=ar.frequencies_hz, fs=4)
            np.testing.assert_allclose(ar.amplitude[0, 0], abs(h), rtol=1e-9)

    def test_joint_median(self):
        w = self.a.estimation.windows[1]
        # 28 个高值集中在两路的少数阶及第三路全部阶。先分别取中位数会错选第一格。
        amplitude = np.ones((3, 18, 2))
        amplitude[:, :, 0] = 2
        amplitude[:2, :5, 1] = 4
        amplitude[2, :, 1] = 4
        ar = replace(w.ar, frequencies_hz=np.array([0.2, 0.3]), amplitude=amplitude)
        estimates = replace(self.a.estimation, windows=(replace(w, ar=ar),))
        self.assertEqual(ARMedianFusion().fuse(estimates).windows[0].rr_brpm, 18)

    def test_export(self):
        with TemporaryDirectory() as folder:
            save(self.a, folder)
            path = Path(folder) / "estimation"
            self.assertEqual(len(pd.read_csv(path / "sqi.csv")), 22)
            with np.load(path / "sqi_inputs.npz") as inputs:
                np.testing.assert_array_equal(inputs["first_s"], self.a.beats.peak_times)
                np.testing.assert_array_equal(inputs["second_s"], self.a.sqi.second_s)
            with np.load(path / "ar.npz") as data:
                self.assertEqual(data["coefficients"].shape, (21, 3, 18, 20))
                rates = data["frequencies_hz"][data["median_amplitude"].argmax(axis=1)] * 60
                np.testing.assert_allclose(rates, self.a.fusion.to_frame().rr_brpm.dropna())
