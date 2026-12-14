"""Regression tests for the portable Transformer forecasts."""

import unittest
from pathlib import Path
import tempfile
import torch
import numpy as np
from tactile_transformer import TactileTransformer
from transformer_forecast import load_forecaster


class ForecastTests(unittest.TestCase):
    def test_roundtrip(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            for horizon, width in [(10, 24), (30, 24), (30, 48), (50, 24), (50, 48)]:
                with self.subTest(horizon=horizon, width=width):
                    model = TactileTransformer(horizon=horizon, width=width).eval()
                    with torch.no_grad():
                        model.readout.weight.normal_(0, 0.1)
                    path = Path(tmp) / "net.npz"
                    np.savez_compressed(
                        path,
                        mean=np.full(72, 4, np.float32),
                        sd=np.full(72, 2, np.float32),
                        **{k: v.numpy() for k, v in model.state_dict().items()}
                    )
                    predict = load_forecaster(path)
                    x = rng.normal(size=(3, 30, 72)).astype("float32")
                    with torch.no_grad():
                        expected = model((torch.from_numpy(x) - 4) / 2).numpy() * 2 + 4
                    self.assertEqual(predict(x).shape, (3, horizon, 72))
                    np.testing.assert_allclose(predict(x), expected, atol=2e-5)
                    np.testing.assert_allclose(predict(x[0]), expected[0], atol=2e-5)
                    for invalid in (x[:, :-1], x[:, :, :-1], x[:0], x * np.nan):
                        with self.assertRaises(ValueError):
                            predict(invalid)


class RolloutTests(unittest.TestCase):
    def test_open_loop(self):
        from long_report import repeat_three

        # An incrementing sequence must advance by one frame across both joins.
        x = torch.arange(30.0).view(1, 30, 1)

        def extrapolate(z):
            self.assertEqual(z.shape, x.shape)
            return z[:, -10:] + 10

        torch.testing.assert_close(repeat_three(extrapolate, x), x + 30)

    def test_fifty(self):
        from long_report import extend_to_fifty

        x = torch.arange(30.0).view(1, 30, 1)
        future = extend_to_fifty(lambda history: history + 30, x)
        torch.testing.assert_close(future, torch.arange(30.0, 80.0).view(1, 50, 1))


class MaterialSplitTests(unittest.TestCase):
    def test_materials(self):
        import json
        from material import position, split

        rows, held = split(json.loads(Path("results/manifest.json").read_text()))
        self.assertEqual(len(held), 10)
        groups = {}
        for r in rows:
            groups.setdefault(r["split"], set()).add((*position(r), r["angle"]))
        self.assertEqual(groups["train"], groups["tape_familiar"])
        self.assertEqual(groups["wood"], groups["paper"])
        self.assertEqual(groups["paper"], groups["tape_new"])
        self.assertFalse({p[:2] for p in groups["train"]} & set(held))
        self.assertEqual(
            {r["object"] for r in rows if r["split"] == "train"},
            {"woodBar", "woodBarPaper"},
        )
        self.assertEqual(sum(r["split"] == "metal" for r in rows), 340)
