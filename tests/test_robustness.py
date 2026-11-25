"""Minimal robustness regression tests (stdlib unittest, no new deps).

Run:  python tests/test_robustness.py
Covers the hardening fixes: empty/NaN/mismatched inputs, invalid options,
and the frontend-adjacent helpers that must never raise.
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import dsp_advanced as A
import dsp_pipeline as D
import session_tools as S
import ai_postfilter as AI
import esp32_client as E
import app_plots


class TestRobustness(unittest.TestCase):
    def test_dc_blocker_matches_recurrence(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(8000)
        y = A.dc_blocker(x)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(np.all(np.isfinite(y)))
        # spot-check recurrence y[i] = x[i]-x[i-1]+0.995*y[i-1]
        self.assertAlmostEqual(y[0], x[0], places=12)
        self.assertAlmostEqual(y[100], x[100] - x[99] + 0.995 * y[99],
                               places=9)

    def test_de_emphasis_matches_recurrence(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = D.de_emphasis(x, 0.97)
        self.assertAlmostEqual(y[1], 2.0 + 0.97 * 1.0, places=12)
        self.assertAlmostEqual(y[3], 4.0 + 0.97 * y[2], places=12)

    def test_condition_truncates_mismatched(self):
        main = np.ones(16000)
        ref = np.ones(8000)
        m, r = A.condition_inputs(main, ref)
        self.assertEqual(len(m), len(r))
        self.assertEqual(len(m), 8000)

    def test_fblms_rejects_empty(self):
        with self.assertRaises(ValueError):
            A.fblms(np.array([]), np.array([]))

    def test_fblms_tolerates_short_freeze_mask(self):
        fs = 16000
        d = np.random.default_rng(1).standard_normal(fs)
        x = np.random.default_rng(2).standard_normal(fs)
        e, _, mu = A.fblms(d, x, freeze_blocks=np.array([True]))
        self.assertEqual(len(e), fs)
        self.assertTrue(np.all(np.isfinite(e)))

    def test_pipeline_mono_and_nan(self):
        fs = 16000
        main = np.random.default_rng(3).standard_normal(fs)
        main[100] = np.nan
        res = A.run_advanced_pipeline(main, None, fs=fs)
        for k, v in res["stages"].items():
            self.assertTrue(np.all(np.isfinite(v)), k)

    def test_pipeline_skips_bad_notch(self):
        fs = 16000
        main = np.random.default_rng(4).standard_normal(fs)
        ref = np.random.default_rng(5).standard_normal(fs)
        res = A.run_advanced_pipeline(main, ref, fs=fs,
                                      notch_freqs=(1450, 99999),
                                      notch_qs=(30, 30))
        self.assertIn("skip", res["notes"][-2] + res["notes"][-1]
                      or "Notch")

    def test_metrics_empty_and_mismatch(self):
        m = D.compute_metrics(np.array([]), np.array([]))
        self.assertIsNone(m["stoi"])
        m2 = D.compute_metrics(np.ones(100), np.ones(50))
        self.assertTrue(np.isfinite(m2["seg_snr_db"]))

    def test_clean_opts_garbage(self):
        o = S.clean_opts({"taps": "junk", "block": -5,
                          "notch_freqs": "junk,,,",
                          "dtd": "nope", "postfilter": "nope",
                          "ai_prefer": "nope"})
        self.assertEqual(o["taps"], 1024)
        self.assertEqual(o["dtd"], "geigel")
        self.assertTrue(len(o["notch_freqs"]) > 0)
        o2 = S.clean_opts({"notch_freqs": "1450, 1550,3000"})
        self.assertEqual(tuple(o2["notch_freqs"]), (1450, 1550, 3000))

    def test_ai_empty_bypass(self):
        out, info = AI.enhance_with_ai(np.array([]), 16000)
        self.assertEqual(len(out), 0)
        self.assertIn("bypass", info.lower())

    def test_esp32_rejects_bad_seconds(self):
        for bad in (0, -3, float("nan")):
            with self.assertRaises(ValueError):
                E.ESP32AudioClient().capture_stream(bad)

    def test_plots_mismatched_vad(self):
        fs = 16000
        fig = app_plots.fig_vad_mask(np.ones(fs), np.ones(fs // 2, bool),
                                     fs)
        self.assertIsNotNone(fig)


if __name__ == "__main__":
    unittest.main(verbosity=2)
