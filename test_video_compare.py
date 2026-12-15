"""Small consistency and pairing checks for the issue 5 summaries."""

import unittest
from statistics import mean
import numpy as np
from video_compare import measures, paired, rates, trajectories, validate
from video_train import SEEDS


class ComparisonTests(unittest.TestCase):
    def test_ratio_of_totals_and_undefined_skill(self):
        def result(err):
            return dict(windows=1, sse=err, hits005=[36] * 50, hits010=[54] * 50)

        total, leads = measures(result([18] + [72] * 49), result([0] + [144] * 49))
        self.assertEqual(total["accuracy_005_pct"], 50)
        self.assertEqual(total["accuracy_010_pct"], 75)
        self.assertIsNone(leads[0]["skill_pct"])
        self.assertEqual(leads[0]["zero_denominator"], 1)
        self.assertEqual(leads[-1]["skill_pct"], 50)
        self.assertAlmostEqual(
            total["skill_pct"], 100 * (1 - (18 + 49 * 72) / (49 * 144))
        )
        self.assertLess(rates(3, 2, 1, 1, 1)["skill_pct"], 0)

    def test_paired_by_seed(self):
        rows = [
            dict(condition="tape", model=m, seed=s, mse=s * i, mse50=i)
            for m, i in (("video", 1), ("t13", 2))
            for s in reversed(SEEDS)
        ]
        out = paired(rows)
        self.assertEqual([r["delta_mse"] for r in out], [-42, -43, -44])
        self.assertEqual(mean(r["delta_mse50"] for r in out), -1)

    def test_unmatched_trials(self):
        r = dict(windows=4, median_ms=[10] * 50, trials=[dict(trial="a", windows=4)])
        with self.assertRaisesRegex(ValueError, "trial order"):
            validate(r, dict(r, trials=[dict(trial="b", windows=4)]))

    def test_interleaved_xyz_and_boundary(self):
        x = np.arange(240).reshape(80, 3)

        def result(mult):
            return {
                "positions": {
                    "traces": {
                        "A01": {
                            "forecast": x[29:30].repeat(50, axis=0) * mult,
                            "actual": x,
                        }
                    }
                }
            }

        records = dict(video_42=result(2), t13_42=result(3), persistence=result(1))
        check = trajectories(records, [dict(id="A01", condition="positions")])
        self.assertEqual(len(check), 240)
        for j, axis in enumerate("XYZ"):
            a = check[j * 80 : j * 80 + 80]
            self.assertEqual(a[0]["axis"], axis)
            self.assertEqual(a[-1]["actual"], x[-1, j])
            self.assertIsNone(a[29]["video"])
            self.assertEqual(a[30]["frame"], 1)
            self.assertEqual(a[30]["video"], 2 * x[29, j])
            self.assertEqual(a[-1]["t13"], 3 * x[29, j])
            self.assertEqual(a[-1]["persistence"], x[29, j])
