"""Forward, channel-order, and score checks only. No optimizer steps."""

import unittest
from unittest.mock import patch

import torch

from grasp_study import evaluate
from transfer_channel import ChannelTransformer, Y12, without_y12
from transfer_train import metrics
from y12_study import STUDY, WIDTH, RECIPES


class RemovalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(torch.inference_mode())
        torch.manual_seed(51)

    def test_channels(self):
        self.assertEqual(Y12, 34)
        ids = without_y12(torch.arange(72))
        self.assertEqual(ids.tolist(), list(range(34)) + list(range(35, 72)))
        raw = torch.randn(2, 30, 72)
        expected = raw[..., ids]
        raw[..., 34] = float("nan")
        self.assertTrue(torch.equal(without_y12(raw), expected))
        with self.assertRaises(ValueError):
            without_y12(expected)

    def test_model(self):
        net = ChannelTransformer(
            physics=True, width=WIDTH, **RECIPES["scale"]["model"]
        ).eval()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 20_000_000)
        x, ctx = torch.randn(2, 30, 71), torch.randn(2, 8)
        shapes = []
        net.qkv.register_forward_pre_hook(lambda m, args: shapes.append(args[0].shape))
        torch.testing.assert_close(net(x, ctx), x[:, -1:].expand(-1, 50, -1))
        # Exactly 71 signal tokens and one metadata token.
        self.assertEqual(shapes, [(2, 72, WIDTH)])
        with self.assertRaises(ValueError):
            net(torch.rand(2, 30, 72), ctx)

    def test_local_xz(self):
        net = ChannelTransformer(remove_y12=True).eval()
        net.local[0].bias.fill_(0.75)
        net.readout.weight.normal_(std=0.1)
        net.project[0].weight.zero_()
        local = []
        net.local[2].register_forward_pre_hook(lambda m, a: local.append(a[0]))
        x = torch.randn(2, 30, 71)
        a = net(x)
        x[:, -2, 34] += 10  # Z12 is adjacent to X12 after removal.
        b = net(x)
        self.assertEqual(local[0][:, 11, 48:96].count_nonzero().item(), 0)
        self.assertGreater((a[..., 33] - b[..., 33]).abs().max().item(), 0)
        torch.testing.assert_close(a[..., :33], b[..., :33])
        torch.testing.assert_close(a[..., 35:], b[..., 35:])

    def test_common_scoring(self):
        class Last(torch.nn.Module):
            def forward(self, x, ctx=None):
                return x[:, -1:].expand(-1, 50, -1) + x[:, :1] * 0.05

        full = torch.randn(91, 72)
        full[:, 34] *= 1e5
        idx, sd = torch.arange(12), torch.rand(72)
        mask = torch.full((1, len(idx)), 1 / len(idx), dtype=torch.float64)
        keep = without_y12(torch.arange(72))
        compact = without_y12(full)
        net = Last()
        torch.testing.assert_close(
            metrics(net, full, idx, sd, mask, keep=keep),
            metrics(net, compact, idx, without_y12(sd), mask),
        )
        torch.testing.assert_close(
            evaluate(net, full, idx, None, keep=keep),
            evaluate(net, compact, idx, None),
        )

    def test_guard(self):
        with patch.dict("os.environ", {"RUNPOD_POD_ID": ""}):
            with self.assertRaisesRegex(ValueError, "Runpod"):
                STUDY.train()


if __name__ == "__main__":
    unittest.main()
