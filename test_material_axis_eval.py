"""Synthetic checks of transfer scores, window boundaries and trajectory selection."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from material_axis_eval import CONDITIONS, evaluate


class MaterialMetricsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.rows = []
        times = []
        signals = []
        # Distinct clock resets, different repetition counts and a 257-window trial.
        for i, (kind, n, xy, slope) in enumerate(
            [
                ("wood", 60, 0, 1),
                ("train", 60, 1, 99),
                ("paper", 60, 0, 0),
                ("wood", 61, 1, 0),
                ("wood", 60, 1, 4),
                ("tape_new", 60, 1, 98),
                ("metal", 316, 2, 2),
                ("tape_familiar", 60, 3, 3),
            ]
        ):
            self.rows.append(
                dict(
                    split=kind,
                    id=f"trial{i}",
                    n=n,
                    start=sum(map(len, times)),
                    x=xy,
                    y=2,
                    angle=90,
                )
            )
            clock = np.arange(n, dtype=float) * 10
            if kind == "tape_familiar":
                clock[30:] += 20
            times.append(clock)
            z = torch.zeros(n, 72)
            z[:, 4] = slope * torch.arange(n)
            signals.append(z)
        self.data = torch.cat(signals)
        self.ts = np.concatenate(times)

    def read(self, name):
        with (self.out / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    def run_metrics(self, predictor):
        return evaluate(predictor, self.data, self.rows, self.ts, self.out)

    def test_exact_errors_all_windows(self):
        seen = []

        def model(x):
            seen.append(len(x))
            self.assertEqual(tuple(x.shape[1:]), (30, 72))
            # Future is linear. Half the true slope gives 75% skill.
            return (
                x[:, -1:]
                + 0.5 * (x[:, -1:] - x[:, -2:-1]) * torch.arange(1, 31)[None, :, None]
            )

        s = self.run_metrics(model)
        self.assertEqual(set(s), set(CONDITIONS))
        self.assertEqual(sum(seen), 263)
        self.assertEqual(s["metal"]["windows"], 257)
        self.assertEqual(s["wood"]["trials"], 3)
        self.assertEqual(s["wood"]["positions"], 2)
        self.assertEqual(s["tape_familiar"]["lead30"]["median_ms"], 320)
        self.assertEqual(s["tape_familiar"]["intervals_over_20ms"], 1)
        self.assertEqual(s["wood"]["intervals_over_20ms"], 0)
        self.assertIsNone(s["paper"]["skill_pct"])
        self.assertEqual(s["paper"]["zero_denominator_leads"], list(range(1, 31)))
        self.assertEqual(len(self.read("trials")), 6)
        self.assertEqual(len(self.read("lead_times")), 120)
        leads = self.read("leads")
        self.assertEqual(len(leads), 120)
        for row in leads:
            lead = int(row["lead"])
            if row["condition"] == "paper":
                self.assertEqual(row["skill_pct"], "")
                self.assertEqual(row["zero_denominator"], "1")
                continue
            self.assertAlmostEqual(float(row["skill_pct"]), 75)
            if row["condition"] == "wood":
                self.assertAlmostEqual(
                    float(row["persistence_mse"]), 17 * lead**2 / (4 * 72)
                )
                self.assertAlmostEqual(
                    float(row["model_accuracy_pct"]), 100 * (1 - 2 / (4 * 72))
                )
        by_xy = self.read("positions")
        self.assertEqual(len(by_xy), 5 * 30)
        for row in by_xy:
            if row["condition"] == "wood" and row["x"] == "1":
                self.assertEqual(row["windows"], "3")
                self.assertAlmostEqual(
                    float(row["model_mse"]), 4 * int(row["lead"]) ** 2 / (3 * 72)
                )

    def test_trajectories_and_negative_skill(self):
        self.run_metrics(lambda x: x[:, -1:].expand_as(x) + 500)
        bad = self.read("trajectories")
        self.assertLess(float(self.read("leads")[0]["skill_pct"]), 0)
        self.run_metrics(lambda x: x[:, -1:].expand_as(x))
        good = self.read("trajectories")
        self.assertEqual(len(good), 480)
        for a, b in zip(bad, good):
            self.assertEqual(
                {k: v for k, v in a.items() if k != "predicted"},
                {k: v for k, v in b.items() if k != "predicted"},
            )
            t = int(a["frame"])
            if t <= 0:
                self.assertEqual((a["persistence"], a["predicted"]), ("", ""))
            else:
                self.assertEqual(float(a["predicted"]), float(b["predicted"]) + 500)
            if a["condition"] == "wood" and a["example"] == "high_change":
                self.assertEqual(
                    (a["trial"], a["taxel"], a["axis"]), ("trial4", "2", "Y")
                )
                self.assertEqual(float(a["actual"]), 4 * (29 + t))

    def test_threshold_and_invalid_predictions(self):
        summary = self.run_metrics(lambda x: x[:, -1:].expand_as(x) + 0.1)
        self.assertEqual(summary["paper"]["model_accuracy_pct"], 100)
        for predict in [lambda x: x[:, :29], lambda x: x * float("nan")]:
            with self.assertRaisesRegex(ValueError, "prediction"):
                self.run_metrics(predict)
        self.ts[29] = self.ts[28]
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.run_metrics(lambda x: x)
