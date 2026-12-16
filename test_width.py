"""Synthetic forward-only tests of the width sweep and shared recipe."""

import unittest
from unittest.mock import patch
import torch

from transfer_channel import ChannelTransformer
from width_study import TOTAL, WIDTHS, train


class TestWidth(unittest.TestCase):
    @torch.inference_mode()
    def test_widths(self):
        x = torch.randn(2, 30, 72)
        context = torch.randn(2, 8)
        for w, p in zip(WIDTHS, (36828, 132060, 502236), strict=True):
            with self.subTest(width=w):
                model = ChannelTransformer(physics=True, width=w).eval()
                self.assertEqual(sum(p.numel() for p in model.parameters()), p)
                torch.testing.assert_close(
                    model(x, context), x[:, -1:].expand(2, 50, 72)
                )
                model.readout.weight.normal_(std=0.1)
                y = model(x, context)
                self.assertTrue(torch.isfinite(y).all())
                permutation = torch.randperm(24)

                def permute(z):
                    return z.unflatten(-1, (24, 3))[:, :, permutation].flatten(-2)

                torch.testing.assert_close(
                    permute(y), model(permute(x), context), atol=1e-5, rtol=1e-5
                )
                self.assertGreater((model(x, context + 1) - y).abs().max().item(), 0)

    def test_constraints(self):
        self.assertEqual(TOTAL, 7464)
        for width in (0, 23, 3.5):
            with self.assertRaises(ValueError):
                ChannelTransformer(physics=True, width=width)
        with patch.dict("os.environ", {"RUNPOD_POD_ID": ""}):
            with self.assertRaisesRegex(ValueError, "Runpod"):
                train()


if __name__ == "__main__":
    unittest.main()
