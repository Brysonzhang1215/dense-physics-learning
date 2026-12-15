"""Forward-only checks for the 144-token models, grouped selection and table math."""

import unittest
import torch
from transfer_model import build
from transfer_train import criterion, rate, loss_for
from transfer_report import describe, match


class TestTransfer(unittest.TestCase):
    @torch.inference_mode()
    def test_patch_sharing_and_context(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(987)
            for kind in ("patch", "depth"):
                m = build(kind).eval()
                x = torch.randn(2, 30, 72)
                self.assertTrue(torch.equal(m(x), x[:, [-1]].expand(-1, 50, -1)))
                torch.nn.init.normal_(m.readout[-1].weight, std=0.01)
                y = m(x)
                self.assertEqual(y.shape, (2, 50, 72))
                self.assertTrue(torch.isfinite(y).all())
                z = x.clone()
                z[0, :, 71] += 1
                self.assertGreater(float((m(z)[0, :, 0] - y[0, :, 0]).abs().max()), 0)
                torch.testing.assert_close(m(z)[1], y[1])
                perm = torch.randperm(24)

                def reorder(a):
                    return a.unflatten(-1, (24, 3))[:, :, perm, :].flatten(2)

                torch.testing.assert_close(
                    m(reorder(x)), reorder(y), rtol=1e-4, atol=2e-6
                )
                with self.assertRaises(ValueError):
                    m(x[:, :29])

    def test_equal_group_weight(self):
        b = dict(mse=1, raw_mse=2, groups=[1, 1, 1, 1, 1, 1, 1, 100])
        a = dict(mse=0.5, raw_mse=1, groups=[1, 1, 1, 1, 1, 1, 1, 0])
        self.assertAlmostEqual(criterion(b, b), 1)
        self.assertAlmostEqual(criterion(a, b), (0.5 + 0.5 + 7 / 8) / 3)
        self.assertEqual(rate(96, 100), 0.001)
        self.assertAlmostEqual(rate(100, 100), 0.0001)
        self.assertEqual(loss_for("patch", torch.tensor([2.0, -2.0])).item(), 4.0)
        self.assertGreater(loss_for("depth", torch.tensor([2.0, -2.0])).item(), 4.0)

    def test_mismatched_trials_rejected(self):
        data = dict(
            windows=1,
            trials=[dict(trial="a", windows=1, sse=50, sse50=1)],
            sse=[1] * 50,
        )
        match(data, data)
        with self.assertRaises(ValueError):
            match(data, dict(windows=1, trials=[dict(trial="b", windows=1)]))
        self.assertEqual(describe([1.0, 2.0, 3.0])["sd"], 1)
        self.assertIsNone(describe([1.0, None])["mean"])
