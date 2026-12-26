"""Targeted invariants for short-window fingerprints; fixtures are synthetic unit inputs only."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ["WIFI_RUN"] = "test-fixtures"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from actions import interval, state, stop, wknn  # noqa: E402
from model import encode, matched  # noqa: E402
from online import Engine, Problem  # noqa: E402
from radio import build  # noqa: E402


class Fingerprints(unittest.TestCase):
    def test_mask_disambiguates_floor_and_absence(self):
        encoded = encode(np.array([[-110.0, np.nan, -30.0, -70.0]]))
        np.testing.assert_array_equal(encoded, [[0, 0, 1, 0.5, 1, 0, 1, 1]])

    def test_only_visible_readings_enter_the_average(self):
        scans = np.array([[-33, np.nan], [-33, np.nan], [-30, -63], [-36, -67], [-38, -62]])
        x = build(scans)
        np.testing.assert_allclose(x[2], [-32, -63])
        self.assertTrue(np.isnan(x[1, 1]))
        scans[3:] = -110.0
        np.testing.assert_allclose(build(scans)[:3], x[:3], equal_nan=True)

    def test_matched_preserves_counts_and_residuals(self):
        full = np.array([[-50.0, -40.0, np.nan, -83.0, -98.0]])
        short = np.array([[-48.0, np.nan, np.nan, -87.0, np.nan]])
        changed = matched(full, short, np.random.default_rng(19))
        self.assertEqual(int(np.isfinite(changed).sum()), 2)
        self.assertTrue(np.isnan(changed[0, 2]))
        np.testing.assert_allclose(np.sort((changed - full)[np.isfinite(changed)]), [-4, 2])

    def test_wknn_has_deterministic_ties_and_blank_fallback(self):
        train = np.array([[-50.0], [-50.0], [-70.0]])
        y = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 3.0]])
        points = wknn(train, y, np.array([[-50.0], [np.nan]]), k=1)
        np.testing.assert_allclose(points, [y[0], y.mean(0)])

    def test_inclusive_threshold_and_forced_fourth_frame(self):
        n, d = state(
            np.array([[[-30, np.nan], [-30, np.nan], [-30, -80], [-30, -80]]]),
            np.array([[[1.0, 1.0], [1.0, 1.0], [6.0, 1.0], [6.0, 1.0]]]),
        )
        np.testing.assert_allclose(n, [[0, 0.5, 0]])
        np.testing.assert_array_equal(stop(n, d, 0.15, 2), [2])
        np.testing.assert_array_equal(
            stop(
                np.array([[0.15, 0.18, 0.1], [0.22, 0.3, 0.22]]),
                np.array([[2.0, 8.0, 1.0], [1.0, 1.0, 3.0]]),
                0.15,
                2,
            ),
            [2, 4],
        )

    def test_cluster_count_and_deterministic_draws(self):
        result = interval([1.0, -1.0, 0.0, 2.0], ["a", "a", "b", "b"], reps=200)
        self.assertEqual(
            (result["groups"], result["wins"], result["losses"], result["ties"]), (2, 2, 1, 1)
        )
        self.assertEqual(result["gain"], 0.5)
        self.assertEqual(result["low"], 0.0)
        self.assertEqual(result["high"], 1.0)


class Causality(unittest.TestCase):
    def setUp(self):
        self.engine = Engine.__new__(Engine)
        self.engine.models = []
        self.engine.names = {"A": 0, "B": 1}
        self.engine.rule = {"d": 2, "q": 0.15}
        self.engine.training = {"x": np.zeros((1, 5, 2)), "y": np.zeros((1, 2))}
        self.frames = [dict(ms=i, signals={"A": -40}) for i in range(4)]

    def test_truth_and_nonchronological_scans_are_rejected(self):
        with self.assertRaisesRegex(Problem, "FIELDS"):
            self.engine.process({"frames": self.frames, "truth": [0, 0]})
        with self.assertRaisesRegex(Problem, "TIME"):
            self.engine.process({"frames": self.frames[::-1]})
        with self.assertRaisesRegex(Problem, "NO_OVERLAP"):
            self.engine.process({"frames": [{"ms": 1, "signals": {"C": -40}}]})

    def test_guard_remembers_previous_trigger_without_looking_ahead(self):
        def positions(_, x):
            return np.array([[[0.0, 0.0], [0.0, 0.0], [8.0, 0.0], [9.0, 0.0]]])[:, : len(x)]

        self.frames[2]["signals"]["B"] = -55
        with patch("online.forward", side_effect=positions):
            for n, expected in enumerate([(None, None), (2, None), (2, 3), (2, 3)], 1):
                r = self.engine.process({"frames": self.frames[:n]})
                self.assertEqual((r["stop"], r["guard"]), expected)
            self.frames[2]["signals"].pop("B")
            self.assertEqual(self.engine.process({"frames": self.frames})["guard"], 4)


if __name__ == "__main__":
    unittest.main()
