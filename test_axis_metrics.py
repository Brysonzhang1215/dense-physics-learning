"""Numerical and leakage checks for the 30→30 inner-validation metrics."""

import json
import unittest

import numpy as np
import torch

from axis_metrics import (
    TOLERANCES,
    paired_interval,
    score,
    score_epoch,
    train_thresholds,
)
from run import batch, persistence, velocity


def repeat(x):
    return persistence(x, 30)


class AxisMetricTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        self.data = torch.full((309, 72), float("nan"))
        # Absolute starts have gaps. Any crossing of a trial boundary reads NaN.
        # Wood and paper share an XY group. Only taxel 2, axis Y changes.
        trials = [
            ("train", "woodBar", 2, 0, 60, 0),
            ("val", "woodBar", 3, 70, 60, 1),
            ("val", "woodBarPaper", 3, 140, 60, -2),
            ("val", "brush", 3, 210, 61, 0),
        ]
        for split, obj, x, start, n, speed in trials:
            self.rows.append(
                dict(split=split, object=obj, x=x, y=0, id=str(start), start=start, n=n)
            )
            trial = self.data[start : start + n]
            trial.zero_()
            trial[:, 4] = speed * torch.arange(n) / 128
        self.train = torch.tensor([0])
        self.val = torch.tensor([70, 140, 210, 211])

    def measure(self, predict):
        return score(predict, self.data, self.rows, self.train, self.val)

    def test_observables_and_aggregation(self):
        result = self.measure(repeat)
        json.dumps(result, allow_nan=False)
        x, y = batch(self.data, self.val, 30, 30)
        changes = (y - x[:, -1:]).double().numpy()
        mse = np.mean(changes**2)
        self.assertAlmostEqual(result["mse"], mse)
        self.assertAlmostEqual(result["mae"], np.abs(changes).mean())
        self.assertAlmostEqual(result["change_r2"], 1 - mse / changes.var())
        for cut in TOLERANCES:
            self.assertEqual(
                result["tolerance"][str(cut)], np.mean(np.abs(changes) <= cut)
            )
        self.assertEqual(result["direction_count"], 60)
        self.assertEqual(result["direction_accuracy"], 0)
        np.testing.assert_allclose(result["lead_mse"], np.mean(changes**2, axis=(0, 2)))
        self.assertAlmostEqual(
            result["bands"]["21-30"]["mse"], np.mean(changes[:, 20:] ** 2)
        )
        self.assertEqual(result["axis"]["X"]["mse"], 0)
        self.assertAlmostEqual(result["axis"]["Y"]["mse"], 3 * mse)
        self.assertAlmostEqual(result["taxel"]["2"]["mse"], 24 * mse)
        self.assertEqual(result["positions"]["wood/3/0"]["trials"], 2)
        self.assertEqual(result["positions"]["wood/3/0"]["windows"], 2)
        self.assertEqual(result["trials"]["210"]["windows"], 2)
        self.assertEqual(result["subsets"]["low"]["windows"], 2)
        self.assertEqual(result["low_mse"], 0)
        self.assertAlmostEqual(result["high_mse"], mse * 2)
        self.assertEqual(result["subsets"]["abrupt"]["sse_share"], 1)
        self.assertEqual(result["subsets"]["quiet_high_offset"]["windows"], 0)
        self.assertIsNone(result["subsets"]["quiet_high_offset"]["skill"])
        self.assertEqual(result["uncertainty"]["positions"], 2)
        stats = score_epoch(
            repeat, self.data, self.train, self.val, result["thresholds"]
        )
        for k, v in stats.items():
            self.assertEqual(v, result[k])

    def test_perfect_prediction_and_paired_groups(self):
        pred = self.measure(lambda x: velocity(x, 30))
        self.assertEqual(pred["mse"], 0)
        self.assertEqual(pred["direction_accuracy"], 1)
        self.assertEqual(pred["change_r2"], 1)
        comparison = paired_interval(pred, self.measure(repeat))
        self.assertEqual(comparison["skill"], 1)
        self.assertEqual(comparison["position_wins"], 1)
        self.assertEqual(comparison["trial_wins"], 2)
        self.assertEqual(comparison["bootstrap_position_95"], [1, 1])
        self.assertLess(
            comparison["valid_draws"], 4000
        )  # no ratio for all-static draws

    def test_zero_variance_and_training_only_thresholds(self):
        self.data[:60] = torch.arange(60)[:, None] / 8
        thresholds = train_thresholds(self.data, self.train)
        self.assertAlmostEqual(thresholds["direction_min"], 0.125)
        self.data[60:] = 0
        flat = self.measure(repeat)
        self.assertEqual(flat["thresholds"], thresholds)
        for key in ("skill", "change_r2", "direction_accuracy"):
            self.assertIsNone(flat[key])
        json.dumps(flat, allow_nan=False)

    def test_reject_leakage_invalid_forecasts_and_missing_windows(self):
        with self.assertRaisesRegex(ValueError, "invalid forecast"):
            self.measure(lambda x: x[:, :1])
        with self.assertRaisesRegex(ValueError, "invalid forecast"):
            self.measure(lambda x: x * float("nan"))
        with self.assertRaisesRegex(ValueError, "val windows"):
            score(repeat, self.data, self.rows, self.train, self.val[:-1])
        self.rows[2]["x"] = 2
        with self.assertRaisesRegex(ValueError, "position leakage"):
            self.measure(repeat)


if __name__ == "__main__":
    unittest.main()
