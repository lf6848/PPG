import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from ppg import Pipeline, load_config
from ppg.data.synthetic import demo
from ppg.fusion.ar_median import ARMedianFusion


class LocalPeaks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runner = Pipeline()
        record = demo()
        cls.pairs = [
            (runner.run(record, name), runner.run(record, name + "Local"))
            for name in ("Pimentel32", "Pimentel64")
        ]

    def test_only_fusion_changes(self):
        for (base, local), count in zip(self.pairs, (22, 6)):
            self.assertEqual(
                local.config, dict(base.config, id=base.config["id"] + "Local", fusion="ar_local")
            )
            self.assertIs(base.estimation, local.estimation)
            self.assertIsNot(base.fusion, local.fusion)
            self.assertEqual(local.fusion.fusion, "ar_local")
            frame = local.fusion.to_frame()
            self.assertEqual(len(frame), count)
            self.assertEqual(frame.rr_brpm.count(), count - 1)
            self.assertAlmostEqual(frame.rr_brpm.median(), 15)
            self.assertEqual(local.fusion.windows[0].reason, base.fusion.windows[0].reason)
        with self.assertRaises(ValueError):
            Pipeline().run(demo(), dict(load_config("B"), fusion="ar_local"))

    def select(self, values, outside):
        estimation = self.pairs[0][0].estimation
        window = estimation.windows[1]
        ar = replace(window.ar, amplitude=np.tile(values, (3, 18, 1)))
        test = replace(estimation, windows=(replace(window, ar=ar),))
        with patch(
            "ppg.fusion.ar_median.amplitude_response", return_value=np.tile(outside, (3, 18, 1))
        ) as response:
            fused = ARMedianFusion(local=True).fuse(test).windows[0]
        np.testing.assert_array_equal(response.call_args.args[1], [39, 651])
        return fused

    def test_edge_slope_and_true_peaks(self):
        y = np.ones(611)
        y[[0, 140, 210, 610]] = [8, 6, 6, 9]
        w = self.select(y, [10, 10])
        self.assertAlmostEqual(w.rr_brpm, 18)
        np.testing.assert_allclose(w.details["local_peaks_brpm"], [18, 25])
        self.assertEqual(w.details["band_max_brpm"], 65)
        self.assertEqual(self.select(y, [7, 10]).rr_brpm, 4)
        self.assertEqual(self.select(y, [10, 8]).rr_brpm, 65)

    def test_no_peak(self):
        w = self.select(np.arange(611, 0, -1), [612, 0])
        self.assertEqual(w.reason, "no_local_peak")
        self.assertTrue(np.isnan(w.rr_brpm))
        self.assertFalse(w.artifact)
        self.assertEqual(len(w.details["local_peaks_brpm"]), 0)

    def test_plateau(self):
        y = np.ones(611)
        y[119:122] = 5
        self.assertEqual(self.select(y, [2, 2]).details["peak_index"], 120)
