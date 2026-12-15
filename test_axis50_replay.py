"""Full-split checks for the 50-frame predictions and the 30+20 comparator."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from axis_eval import origins, read, restore
from axis_rollout50 import extend
from axis_train import preflight, results_root, verified_data
from axis_weights import load_forecaster, model_dir
from run import batch

ROOT = results_root(50)


class HorizonTests(unittest.TestCase):
    def test_reuse_predictions_only(self):
        seen = []
        x = torch.zeros(3, 30, 72)

        def predictor(inp):
            seen.append(inp.clone())
            ramp = torch.arange(1, 31, device=inp.device).view(1, -1, 1)
            return inp[:, -1:] + ramp

        pred = extend(predictor, x)
        self.assertEqual(len(seen), 2)
        torch.testing.assert_close(seen[1], pred[:, :30])
        torch.testing.assert_close(
            pred, torch.arange(1.0, 51.0).view(1, -1, 1).expand(3, -1, 72)
        )

    @unittest.skipUnless(Path("data/raw.npy").is_file(), "requires audited array")
    def test_training_frames_unchanged(self):
        with patch("axis_train.write") as save:
            preflight(50)
        stats = save.call_args.args[1]
        self.assertEqual(
            (
                stats["training_frames"],
                stats["train"],
                stats["validation"],
                stats["updates_per_epoch"],
            ),
            (672845, 419255, 17033, 1638),
        )

    @unittest.skipUnless(Path("data/raw.npy").is_file(), "requires audited array")
    @torch.inference_mode()
    def test_replay_and_full_horizon_alignment(self):
        rows, data, mu, sd, _, val = verified_data(50)
        cases = origins(rows, data, 50)
        starts = torch.tensor([s for _, s, _ in cases], device=data.device)
        self.assertEqual(len(cases), 8)
        self.assertTrue(torch.isin(starts, val).all())
        x, y = batch(data, starts, 30, 50)
        paths = sorted(model_dir(50).glob("*.npz"))
        self.assertTrue(paths)
        for path in paths:
            name = path.stem
            with self.subTest(selection=name):
                folder = (
                    ROOT / name
                    if name != "reference"
                    else Path("debug_results/long50/w24")
                )
                net, best, _ = restore(folder, mu, sd, name, horizon=50)
                out = net(x)
                d = read(ROOT / "diagnostics" / (name + ".json"))
                self.assertEqual(d["windows"], 17033)
                np.testing.assert_allclose(
                    best["val"]["lead_mse"], d["lead_mse"], rtol=2e-4
                )
                self.assertEqual(len(d["lead_mse"]), 50)
                self.assertAlmostEqual(
                    np.mean(d["lead_mse"][30:]), d["lead_ranges"]["31-50"]["mse"]
                )
                for i, e in enumerate(d["examples"]):
                    self.assertEqual(cases[i], (e["trial"], e["start"], e["channel"]))
                    np.testing.assert_allclose(
                        out[i, :, e["channel"]].cpu(),
                        e["prediction"],
                        rtol=2e-4,
                        atol=2e-5,
                    )
                    np.testing.assert_allclose(
                        y[i, :, e["channel"]].cpu(), e["actual"], rtol=2e-4, atol=2e-5
                    )
                raw = x.cpu() * sd.cpu().float() + mu.cpu().float()
                pred = load_forecaster(name, horizon=50)(raw)
                self.assertEqual(pred.shape, (8, 50, 72))
                np.testing.assert_allclose(
                    pred,
                    out.cpu() * sd.cpu().float() + mu.cpu().float(),
                    rtol=2e-4,
                    atol=0.08,
                )

    def test_report_uses_matched_origins(self):
        summary = ROOT / "direct_vs_rollout.csv"
        if not summary.exists():
            self.skipTest("run axis_rollout50.py --compare after scoring")
        import csv

        with summary.open() as f:
            for row in csv.DictReader(f):
                records = [
                    json.loads((ROOT / d / (row["model"] + ".json")).read_text())
                    for d in ["diagnostics", "rollout"]
                ]
                self.assertEqual(
                    records[0]["positions"].keys(), records[1]["positions"].keys()
                )
                for d in records:
                    self.assertEqual(d["windows"], 17033)
                    self.assertAlmostEqual(d["mse"], np.mean(d["lead_mse"]))
                self.assertAlmostEqual(
                    1 - records[0]["mse"] / records[1]["mse"], float(row["gain_all"])
                )


if __name__ == "__main__":
    unittest.main()
