"""Synthetic 30→50 transfer checks with independent clocks and shared XY pairs."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from material_axis_eval import evaluate


def persistence(x):
    return x[:, -1:].expand(-1, 50, -1)


class MaterialMetricsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.rows, times, signals = [], [], []
        for i, (role, obj, n, x, slope) in enumerate(
            [
                ("positions", "woodBar", 80, 0, 1),
                ("train", "woodBar", 80, 1, 99),
                ("positions", "woodBarPaper", 80, 0, 0),
                ("positions", "woodBar", 81, 1, 0),
                ("positions", "woodBar", 80, 1, 4),
                ("excluded", "woodBarTape", 80, 1, 98),
                ("positions", "brush", 80, 2, 2),
                ("positions", "cokeCan", 81, 2, 3),
                ("positions", "pringlesCan", 80, 2, 5),
                ("tape", "woodBarTape", 336, 3, 7),
            ]
        ):
            self.rows.append(
                dict(
                    split=role,
                    object=obj,
                    id=f"trial{i}",
                    n=n,
                    start=sum(map(len, times)),
                    x=x,
                    y=2,
                    angle=90,
                )
            )
            clock = np.arange(n, dtype=float) * 10
            if role == "tape":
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

    def test_all_windows_pooled_only_within_condition(self):
        seen = []

        def model(x):
            seen.append(len(x))
            self.assertEqual(tuple(x.shape[1:]), (30, 72))
            # Half the true slope gives 75% skill on each nonconstant group.
            return (
                x[:, -1:]
                + 0.5 * (x[:, -1:] - x[:, -2:-1]) * torch.arange(1, 51)[None, :, None]
            )

        scores = self.run_metrics(model)
        self.assertEqual(set(scores), {"positions", "tape"})
        a, b = scores["positions"], scores["tape"]
        self.assertEqual(sum(seen), 266)
        self.assertEqual((a["trials"], a["windows"], a["positions"]), (7, 9, 6))
        self.assertEqual((b["trials"], b["windows"], b["positions"]), (1, 257, 1))
        self.assertEqual((a["intervals_over_20ms"], b["intervals_over_20ms"]), (0, 1))
        self.assertEqual((b["lead50"]["median_ms"], b["lead50"]["max_ms"]), (500, 520))
        self.assertEqual(len(self.read("trials")), 8)
        self.assertEqual(len(self.read("lead_times")), 100)
        leads = self.read("leads")
        self.assertEqual(len(leads), 100)
        for row in leads:
            lead = int(row["lead"])
            self.assertEqual(int(row["nominal_ms"]), lead * 10)
            self.assertAlmostEqual(float(row["skill_pct"]), 75)
            # Nine A windows have slopes 0,0,0,1,2,3,3,4,5. B has slope 7.
            weight, active = (
                (64 / 9, 6 / 9) if row["condition"] == "positions" else (49, 1)
            )
            self.assertAlmostEqual(float(row["persistence_mse"]), weight * lead**2 / 72)
            for metric in ("model_accuracy_pct", "persistence_accuracy_pct"):
                self.assertAlmostEqual(float(row[metric]), 100 * (1 - active / 72))
        self.assertEqual(len(self.read("by_xy")), 7)
        by_xy = self.read("positions")
        self.assertEqual(len(by_xy), 7 * 50)
        for row in by_xy:
            if row["object"] == "woodBar" and row["x"] == "1":
                self.assertEqual(row["windows"], "3")
                self.assertAlmostEqual(
                    float(row["model_mse"]), 4 * int(row["lead"]) ** 2 / (3 * 72)
                )
            if row["object"] == "woodBarPaper":
                self.assertEqual((row["zero_denominator"], row["skill_pct"]), ("1", ""))

    def test_trajectories_use_only_observations(self):
        # Tie both channels and all windows on tape. Prefer the lowest index.
        tape = self.data[self.rows[-1]["start"] :]
        tape[:, 5] = tape[:, 4]
        self.run_metrics(persistence)
        first = self.read("trajectories")
        self.assertEqual(len(first), 4 * 80)
        # The final 50 frames cannot be observations of any eligible window.
        # Change every such target, the most active future channel and the model.
        for row in self.rows:
            end = row["start"] + row["n"]
            self.data[end - 50 : end, 0] += 10000
            self.data[end - 50 : end, 4] -= 100
        self.run_metrics(lambda x: persistence(x) + 50000)
        self.assertLess(float(self.read("leads")[0]["skill_pct"]), 0)
        second = self.read("trajectories")
        self.assertEqual(len(second), len(first))
        for a, b in zip(first, second):
            for key in a.keys() - {"actual", "predicted"}:
                self.assertEqual(a[key], b[key])
            self.assertEqual(
                (a["taxel"], a["axis"], a["start_in_trial"]), ("2", "Y", "0")
            )
            t = int(a["frame"])
            if t <= 0:
                self.assertEqual((a["persistence"], a["predicted"]), ("", ""))
            else:
                self.assertEqual(float(b["predicted"]), float(a["predicted"]) + 50000)
            if a["condition"] == "positions":
                obj, slope = (
                    ("brush", 2) if a["example"] == "typical" else ("pringlesCan", 5)
                )
                self.assertEqual(a["object"], obj)
                self.assertAlmostEqual(
                    float(a["history_change_rms"]), slope / np.sqrt(72)
                )
                self.assertEqual(float(a["actual"]), slope * (29 + t))
                if t > 0:
                    self.assertEqual(float(a["actual"]), float(b["actual"]) + 100)
        for j in range(0, len(first), 80):
            self.assertEqual(
                [int(r["frame"]) for r in first[j : j + 80]], list(range(-29, 51))
            )

    def test_zero_denominator_threshold_and_invalid_inputs(self):
        self.data[self.rows[-1]["start"] :] = 0
        s = self.run_metrics(lambda x: persistence(x) + 0.1)
        self.assertEqual(s["tape"]["model_accuracy_pct"], 100)
        self.assertIsNone(s["tape"]["skill_pct"])
        self.assertEqual(s["tape"]["zero_denominator_leads"], list(range(1, 51)))
        for predict in [lambda x: x, lambda x: persistence(x) * float("nan")]:
            with self.assertRaisesRegex(ValueError, "prediction"):
                self.run_metrics(predict)
        self.ts[29] = self.ts[28]
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.run_metrics(persistence)

    def test_irregular_steps_and_manifest_ties(self):
        # A one-frame spike contributes two nonzero steps across 29 × 72.
        # All A windows tie. Reverse row order to rule out sorting by frame ID.
        self.rows.reverse()
        for row in self.rows:
            if row["split"] == "positions":
                start = row["start"]
                self.data[start : start + row["n"]] = 0
                self.data[start + 20, 71] = 3
        self.run_metrics(persistence)
        for record in self.read("trajectories"):
            if record["condition"] == "positions":
                self.assertEqual(record["trial"], "trial8")
                self.assertEqual((record["taxel"], record["axis"]), ("24", "Z"))
                self.assertAlmostEqual(
                    float(record["history_change_rms"]), np.sqrt(18 / (29 * 72))
                )
