"""Forward-only checks for the 20M Transformer."""

import unittest
from unittest.mock import patch

import torch

from twenty_study import PARAMS, RECIPES, WIDTH, train
from transfer_channel import ChannelTransformer


class TwentyTests(unittest.TestCase):
    @torch.inference_mode()
    def test_model(self):
        net = ChannelTransformer(
            physics=True, width=WIDTH, **RECIPES["scale"]["model"]
        ).eval()
        self.assertEqual(PARAMS, 20_000_000)
        self.assertEqual(
            sum(p.numel() for p in net.parameters() if p.requires_grad), PARAMS
        )
        x, context = torch.randn(3, 30, 72), torch.randn(3, 8)
        torch.testing.assert_close(net(x, context), x[:, -1:].expand(3, 50, 72))
        net.readout.weight.normal_(std=0.01)
        out = net(x, context)
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreater(float((out - net(x, context + 1)).abs().max()), 0.0)
        perm = torch.randperm(24)

        def reorder(v):
            return v.unflatten(-1, (24, 3))[:, :, perm].flatten(-2)

        torch.testing.assert_close(
            reorder(out), net(reorder(x), context), atol=1e-5, rtol=1e-5
        )

    def test_guard(self):
        with patch.dict("os.environ", {"RUNPOD_POD_ID": ""}):
            with self.assertRaisesRegex(ValueError, "Runpod"):
                train()


if __name__ == "__main__":
    unittest.main()
