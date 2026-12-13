import unittest
import torch
from debug_models import build
from run import CONFIG, batch, persistence


class DebugTests(unittest.TestCase):
    def test_no_lookahead_and_learnable(self):
        for i, h in CONFIG.values():
            for kind in ["gru", "level", "shared", "linear", "tracegru"]:
                with self.subTest(context=i, kind=kind):
                    m = build(kind, i, h)
                    if kind in ("level", "gru"):
                        self.assertEqual(sum(p.numel() for p in m.parameters()), 103496)
                    raw = torch.randn(i + h, 72, requires_grad=True)
                    x, y = batch(raw, torch.tensor([0]), i, h)
                    pred = m(x)
                    self.assertEqual(pred.shape, y.shape)
                    torch.testing.assert_close(pred, persistence(x, h), rtol=0, atol=0)
                    opt = torch.optim.AdamW(m.parameters(), lr=0.001)
                    (pred - y.detach()).square().mean().backward()
                    self.assertTrue(torch.isfinite(raw.grad).all())
                    self.assertEqual(raw.grad[i:].abs().sum().item(), 0.0)
                    opt.step()
                    new = m(x)
                    self.assertFalse(torch.equal(new, pred))
                    changed = raw.clone().detach()
                    changed[i:] += 1000.0
                    torch.testing.assert_close(
                        m(batch(changed, torch.tensor([0]), i, h)[0]), new
                    )
                    if kind != "level":
                        shift = torch.randn(1, 1, 72)
                        torch.testing.assert_close(
                            m(x + shift) - shift, new, atol=1e-5, rtol=1e-5
                        )
                    if kind in ("linear", "shared", "tracegru"):
                        order = torch.randperm(72)
                        torch.testing.assert_close(m(x[:, :, order]), new[:, :, order])


class InferenceTests(unittest.TestCase):
    def test_flat_input(self):
        import numpy as np
        from forecast import forecast

        for key, (i, h) in CONFIG.items():
            example = np.full((2, i, 72), 16000, dtype=np.float32)
            z = forecast(key, example)
            self.assertEqual(z.shape, (2, h, 72))
            self.assertTrue(np.isfinite(z).all())
            np.testing.assert_allclose(z[0], forecast(key, example[0]), atol=0.01)
            with self.assertRaises(ValueError):
                forecast(key, example[:, 1:])

    def test_split(self):
        import json
        from pathlib import Path
        from debug_train import positions

        rows = json.loads(Path("results/manifest.json").read_text())
        alt = positions(rows)
        self.assertEqual(
            {r["id"] for r in alt}, {r["id"] for r in rows if r["split"] == "train"}
        )
        self.assertEqual(len([r for r in alt if r["split"] == "val"]), 130)
        taken = {}
        for r in alt:
            g = (
                "wood" if r["object"].startswith("woodBar") else r["object"],
                r["x"],
                r["y"],
            )
            self.assertEqual(taken.setdefault(g, r["split"]), r["split"])
