"""Synthetic forward checks for the compact 72-token Transformer."""

import unittest

import torch

from transfer_channel import ChannelTransformer


class ChannelTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.fork_rng(devices=[])
        self.enterContext(rng)
        self.enterContext(torch.inference_mode())
        torch.manual_seed(42)
        self.net = ChannelTransformer().eval()
        self.x = torch.randn(3, 30, 72)

    def test_shape_and_persistence(self):
        self.assertEqual(sum(p.numel() for p in self.net.parameters()), 34044)
        for x in (self.x, torch.ones_like(self.x)):
            pred = self.net(x)
            self.assertEqual(pred.shape, (3, 50, 72))
            self.assertTrue(torch.equal(pred, x[:, -1:].expand_as(pred)))
        for shape in ((1, 31, 72), (30, 72), (0, 30, 72), (1, 30, 71)):
            with self.assertRaises(ValueError):
                self.net(torch.zeros(shape))

    def test_branch_scales_and_lead_alignment(self):
        bias = torch.linspace(-1, 1, 50)
        self.net.readout.bias.copy_(bias)
        self.net.linear.weight[:, 0] = 0.5
        self.net.linear.weight[:, -1] = -0.25
        diff = self.x.diff(dim=1)
        rms = (diff.square().mean(1, keepdim=True) + 1e-6).sqrt()
        linear = 0.5 * diff[:, :1] - 0.25 * diff[:, -1:]
        expected = self.x[:, -1:] + linear + rms * bias.view(1, 50, 1)
        torch.testing.assert_close(self.net(self.x), expected)

    def test_local_and_global_context(self):
        self.net.readout.weight.normal_(std=0.1)
        # The last taxel in sample zero changes only the first sample.
        far = self.x.clone()
        far[0, 20, -1] += 10
        a, b = self.net(self.x), self.net(far)
        self.assertGreater((a[0, :, 0] - b[0, :, 0]).abs().max().item(), 1e-6)
        torch.testing.assert_close(a[1:], b[1:])
        # Isolate the local branch. Y still informs X on the same taxel.
        self.net.project[0].weight.zero_()
        near = self.x.clone()
        near[0, 20, 1] += 10
        a, b = self.net(self.x), self.net(near)
        self.assertGreater((a[0, :, 0] - b[0, :, 0]).abs().max().item(), 1e-6)
        torch.testing.assert_close(a[:, :, 3:], b[:, :, 3:])

    def test_taxel_permutation_and_dropout(self):
        self.net.readout.weight.normal_(std=0.1)
        order = torch.randperm(24)

        def permute(z):
            return z.unflatten(-1, (24, 3))[:, :, order, :].flatten(-2)

        pred = self.net(self.x)
        self.assertTrue(torch.equal(pred, self.net(self.x)))
        torch.testing.assert_close(self.net(permute(self.x)), permute(pred))
        self.net.train()
        self.assertFalse(torch.equal(self.net(self.x), self.net(self.x)))
        self.net.eval()
        self.assertTrue(torch.equal(pred, self.net(self.x)))


if __name__ == "__main__":
    unittest.main()
