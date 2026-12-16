"""Synthetic checks only. No fitting or updates from data."""

import unittest
from unittest.mock import patch

import torch

from million_study import WIDTH, PARAMS, RECIPES, train
from transfer_channel import ChannelTransformer
from transfer_train import update_average, vary_gain


class MillionTests(unittest.TestCase):
    @torch.inference_mode()
    def test_forward(self):
        x, ctx = torch.randn(3, 30, 72), torch.randn(3, 8)
        for options in RECIPES.values():
            net = ChannelTransformer(
                physics=True, width=WIDTH, **options["model"]
            ).eval()
            self.assertEqual(
                sum(p.numel() for p in net.parameters() if p.requires_grad), PARAMS
            )
            self.assertEqual(PARAMS, 1_000_000)
            torch.testing.assert_close(net(x, ctx), x[:, -1:].expand(3, 50, 72))
            net.readout.weight.normal_(std=0.01)
            other = ChannelTransformer(
                physics=True, width=WIDTH, **options["model"]
            ).eval()
            other.load_state_dict(net.state_dict())
            torch.testing.assert_close(other(x, ctx), net(x, ctx))
            self.assertTrue(torch.isfinite(net(x, ctx)).all())

    def test_gain(self):
        x = torch.ones(5, 30, 72)
        x[:, -1] = 0
        y = -torch.ones(5, 50, 72)
        a, b = vary_gain(x, y, 0.3, torch.Generator().manual_seed(3))
        torch.testing.assert_close(a[:, -1], x[:, -1])
        gain = a[:, :1, ::3].repeat_interleave(3, dim=-1)
        self.assertGreater(float(gain.std()), 0)
        torch.testing.assert_close(a, x * gain)
        torch.testing.assert_close(b, y * gain)

    @torch.inference_mode()
    def test_average(self):
        a, b = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
        for p in b.parameters():
            p.fill_(2)
        update_average(a, b, 0.995, 1)
        for p in b.parameters():
            p.fill_(4)
        update_average(a, b, 0.995, 2)
        update_average(a, b, 0.995, 500)
        for p in a.parameters():
            torch.testing.assert_close(p, torch.full_like(p, 3.005))

    def test_guard(self):
        with patch.dict("os.environ", {"RUNPOD_POD_ID": ""}):
            with self.assertRaisesRegex(ValueError, "Runpod"):
                train()


if __name__ == "__main__":
    unittest.main()
