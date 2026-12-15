"""Synthetic validation and history matching for 30 observations and 50 targets."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from axis_metrics import score, score_epoch, train_thresholds
from axis_neighbors import baseline_errors, example, matches, output_dir
from debug_train import MANIFEST
from run import persistence
from tactile_transformer import TactileTransformer


def repeat(x):
    return persistence(x, 50)


class FiftyMetricTests(unittest.TestCase):
    def setUp(self):
        # Gaps of NaNs make off-by-one errors observable.
        self.rows = [
            dict(id=str(i), start=90 * i, n=n, split=role, object="can", x=i, y=0)
            for i, (role, n) in enumerate([("train", 80), ("val", 80), ("val", 81)])
        ]
        self.train = torch.tensor([0])
        self.val = torch.tensor([90, 180, 181])
        self.data = torch.full((261, 72), torch.nan)
        for r in self.rows:
            self.data[r["start"] : r["start"] + r["n"]].zero_()
        self.data[79] = 5.0
        self.data[169] = 3.0
        self.data[260] = 6.0

    def test_full_horizon_and_common_origins(self):
        r = score(repeat, self.data, self.rows, self.train, self.val, horizon=50)
        json.dumps(r, allow_nan=False)
        self.assertEqual(r["windows"], 3)
        self.assertEqual(len(r["lead_mse"]), 50)
        self.assertEqual(r["lead_mse"][:-1], [0] * 49)
        self.assertEqual(r["lead_mse"][-1], 15)
        self.assertAlmostEqual(r["mse"], 0.3)
        self.assertAlmostEqual(r["mae"], 0.06)
        self.assertEqual(r["direction_count"], 144)
        self.assertAlmostEqual(r["tolerance"]["0.01"], 1 - 2 / 150)
        self.assertEqual(r["thresholds"]["dynamics_median_mse"], 0.5)
        self.assertAlmostEqual(r["positions"]["can/2/0"]["mse"], 0.36)
        self.assertEqual(r["trials"]["2"]["windows"], 2)
        self.assertEqual(r["subsets"]["high"]["windows"], 1)
        self.assertEqual(len(r["bands"]), 5)
        self.assertEqual(r["bands"]["41-50"]["mse"], 1.5)
        self.assertEqual(r["lead_ranges"]["31-50"]["mse"], 0.75)
        earlier = score_epoch(
            lambda x: persistence(x, 30), self.data, self.train, self.val
        )
        self.assertEqual(r["lead_ranges"]["1-30"]["mse"], earlier["mse"])
        self.assertEqual(r["lead_mse"][:30], earlier["lead_mse"])
        self.assertNotIn("lead_ranges", earlier)
        cached = score_epoch(
            repeat, self.data, self.train, self.val, r["thresholds"], horizon=50
        )
        self.assertEqual(cached, {k: r[k] for k in cached})
        self.data[90:].fill_(99.0)
        self.assertEqual(train_thresholds(self.data, self.train, 50), r["thresholds"])

    def test_incompatible_forecasts_and_indices(self):
        with self.assertRaisesRegex(ValueError, "invalid forecast"):
            score_epoch(
                lambda x: persistence(x, 30),
                self.data,
                self.train,
                self.val,
                horizon=50,
            )
        with self.assertRaisesRegex(ValueError, "val windows"):
            score(repeat, self.data, self.rows, self.train, self.val[:-1], 50)
        with self.assertRaisesRegex(ValueError, "30 or 50"):
            score_epoch(repeat, self.data, self.train, self.val, horizon=40)


class FiftyNeighborTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(
                id=str(i),
                start=80 * i,
                n=80,
                split="train" if i else "val",
                object="can",
                x=i,
                y=1,
            )
            for i in range(3)
        ]
        self.data = np.zeros((240, 72), dtype=np.float32)
        self.data[160] = 0.2

    def test_matches_include_lead_fifty_only_after_selection(self):
        before = matches(self.rows, self.data, horizon=50)
        self.data[79] = 5.0
        after = matches(self.rows, self.data, horizon=50)
        np.testing.assert_array_equal(before["anchored_match"], after["anchored_match"])
        self.assertEqual(after["anchored_match"][0], 1)
        self.assertAlmostEqual(after["anchored_future"][0], np.sqrt(0.5))
        self.assertEqual(after["persistence"][0], 0.5)
        info, traces = example(self.rows, self.data, after, 0, horizon=50)
        self.assertEqual(traces.shape, (2, 80))
        self.assertEqual(traces[0, -1], 5)
        self.assertAlmostEqual(info["channel_future_rmse"], np.sqrt(0.5))
        self.assertEqual(output_dir(50), Path("axis50_results/neighbors"))
        self.assertEqual(output_dir(30), Path("axis_results/neighbors"))

    def test_reference_checks_use_the_matching_curve(self):
        self.data[79] = 5.0
        table = matches(self.rows, self.data, horizon=50)
        val = {k: v[~table["train"]] for k, v in table.items()}
        for kind in ["anchored", "absolute"]:
            val[kind + "_close"] = val[kind + "_divergent"] = np.array([False])
        mu, sd = torch.zeros(72), torch.ones(72)
        cfg = dict(
            kind="transformer",
            width=24,
            i=30,
            h=50,
            seed=42,
            alt=False,
            source_manifest=MANIFEST,
        )
        ck = dict(
            config=cfg,
            epoch=5,
            mean=mu,
            sd=sd,
            model=TactileTransformer(horizon=50).state_dict(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "best.pt"
            torch.save(ck, path)
            (folder / "config.json").write_text(json.dumps(cfg))
            curves = folder / "curve.jsonl"
            curves.write_text(json.dumps(dict(epoch=5, best_epoch=5, val={"mse": 0.5})))
            with (
                patch("axis_neighbors.Path", return_value=folder),
                patch("run.D", "cpu"),
            ):
                r = baseline_errors(path, self.rows, self.data, mu, sd, val, horizon=50)
                self.assertEqual(r["validation_mse"], 0.5)
                curves.write_text(
                    json.dumps(dict(epoch=6, best_epoch=6, val={"mse": 0.5}))
                )
                with self.assertRaisesRegex(ValueError, "expected original"):
                    baseline_errors(path, self.rows, self.data, mu, sd, val, horizon=50)


if __name__ == "__main__":
    unittest.main()
