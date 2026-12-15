"""Lightweight checks for checkpoint replay and summary math without raw data."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

import numpy as np
import torch

from regularized_eval import avg, forecaster, summary
from regularized_train import model
from regularized_validation import diagnostic, load_trace
from video_train import SPLIT, save


class ReplayTests(unittest.TestCase):
    def test_raw_api_repeats_last_reading_before_training(self):
        with TemporaryDirectory() as temp, patch("regularized_eval.ROOT", Path(temp)):
            d = Path(temp) / "seed_42"
            d.mkdir()
            cfg = dict(seed=42, kind="regularized", roles_sha256=SPLIT)
            save(
                d / "selected.npz",
                model(),
                cfg,
                0,
                torch.arange(72),
                torch.full((72,), 3.5),
            )
            predict = forecaster()
            raw = np.arange(2 * 30 * 72).reshape(2, 30, 72)
            target = raw[:, [-1]].repeat(50, axis=1)
            np.testing.assert_allclose(predict(raw), target, atol=0.001)
            np.testing.assert_allclose(predict(raw[0]), target[0], atol=0.001)
            for invalid in (
                raw[:, :29],
                raw.reshape(2, 30, 24, 3),
                raw[:0],
                np.full((30, 72), np.nan),
            ):
                with self.assertRaises(ValueError):
                    predict(invalid)

    def test_replay_diagnostic_excludes_only_named_channel(self):
        data = torch.zeros((82, 72))
        data[30:, 34] = 10
        result = diagnostic(
            None, data, torch.arange(3), torch.ones(72), np.array([True, False, False])
        )
        self.assertAlmostEqual(result["mse"], 100 / (3 * 72))
        self.assertEqual(result["mse_without_y12"], 0)
        self.assertAlmostEqual(result["y12_pct"], 100)
        self.assertAlmostEqual(result["pringles_0_45_pct"], 100)
        self.assertEqual(result["mse_without_pringles_0_45"], 0)
        self.assertEqual(len(result["by_lead"]), 50)

    def test_marks_undefined_and_uses_sample_sd(self):
        self.assertIsNone(avg([0.3, None]))
        self.assertEqual(
            summary([{"a": i} for i in (3, 4, 5)], "a"), {"mean": 4, "sd": 1}
        )
        self.assertEqual(summary([{"a": 3}], "a"), {"mean": 3, "sd": None})

    def test_reject_wrong_weights_or_interrupted_fit(self):
        with (
            TemporaryDirectory() as temp,
            patch("regularized_validation.ROOT", Path(temp)),
        ):
            d = Path(temp) / "seed_42"
            d.mkdir()
            cfg = {
                "counts": {"train": {"windows": 318303}},
                "max_updates": 3732,
                "validation_every": 128,
            }
            (d / "config.json").write_text(json.dumps(cfg))
            steps = range(0, 769, 128)
            rows = [
                dict(
                    step=i,
                    windows=i * 256,
                    val_mse=float(abs(i - 128)),
                    val_by_lead=[float(abs(i - 128))] * 50,
                )
                for i in steps
            ]
            (d / "curve.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
            result = dict(step=128, stopped=768, val_mse=0)
            (d / "selection.json").write_text(json.dumps(result))
            self.assertEqual(load_trace(42)[1]["step"], 128)
            for update in (dict(stopped=800), dict(step=0), dict(stopped=640)):
                (d / "selection.json").write_text(json.dumps(result | update))
                with self.assertRaises(ValueError):
                    load_trace(42)


if __name__ == "__main__":
    unittest.main()
