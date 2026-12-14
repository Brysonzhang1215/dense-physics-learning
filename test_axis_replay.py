"""Check data provenance and inference with the released weights."""

from pathlib import Path
import unittest

import numpy as np
import torch

from axis_eval import restore
from axis_train import ROOT, WIDTH, preflight, verified_data
from axis_weights import MODELS, load_forecaster, load_selection
from debug_models import build


class ReplayTests(unittest.TestCase):
    @unittest.skipUnless(Path("data/raw.npy").is_file(), "requires audited raw array")
    def test_complete_manifest_and_scaler(self):
        from unittest.mock import patch

        with patch("axis_train.write") as save:
            preflight()
        stats = save.call_args.args[1]
        self.assertEqual(stats["train_trials"], 3210)
        self.assertEqual(stats["validation_trials"], 130)
        self.assertEqual(stats["training_frames"], 672845)
        self.assertEqual(stats["updates_per_epoch"], 1889)

    def test_inference_and_bad_input(self):
        paths = sorted(MODELS.glob("*.npz"))
        self.assertTrue(paths)
        x = torch.randn(2, 30, 72, generator=torch.Generator().manual_seed(74))
        for path in paths:
            with self.subTest(name=path.stem):
                predict = load_forecaster(path.stem)
                ck = load_selection(path)
                kind = ck["config"]["kind"]
                net = build(kind, 30, 30, WIDTH[kind])
                net.load_state_dict(ck["model"])
                mu, sd = ck["mean"].float(), ck["sd"].float()
                raw = x * sd + mu
                with torch.inference_mode():
                    expected = net.eval()((raw - mu) / sd) * sd + mu
                np.testing.assert_allclose(predict(raw), expected.numpy())
                np.testing.assert_allclose(
                    predict(raw[0]), expected[0].numpy(), rtol=1e-4, atol=1e-4
                )
                for invalid in [x[:, :29], x[:, :, :71], x[:0], x * float("inf")]:
                    with self.assertRaises(ValueError):
                        predict(invalid)

    @unittest.skipUnless(Path("data/raw.npy").is_file(), "requires audited raw array")
    def test_selected_forecasts(self):
        from axis_eval import read, origins

        rows, data, mu, sd, *_ = verified_data()
        ids = origins(rows, data)
        for path in sorted(MODELS.glob("*.npz")):
            name = path.stem
            folder = ROOT / name
            if name == "reference":
                folder = (
                    Path("reference")
                    if Path("reference").exists()
                    else Path("debug_results/long30/w24")
                )
            with self.subTest(name=name), torch.inference_mode():
                net, best, cfg = restore(folder, mu, sd, name)
                details = read(ROOT / "diagnostics" / (name + ".json"))
                self.assertEqual(
                    details["params"], sum(p.numel() for p in net.parameters())
                )
                np.testing.assert_allclose(
                    best["val"]["lead_mse"], details["lead_mse"], rtol=2e-4
                )
                examples = details["examples"]
                self.assertEqual(len(ids), 8)
                self.assertEqual(
                    [(e["trial"], e["start"], e["channel"]) for e in examples], ids
                )
                batch = torch.stack([data[s : s + 30] for _, s, _ in ids])
                for p, e in zip(net(batch), examples):
                    np.testing.assert_allclose(
                        p[:, e["channel"]].cpu().numpy(),
                        e["prediction"],
                        atol=2e-5,
                        rtol=2e-4,
                    )


if __name__ == "__main__":
    unittest.main()
