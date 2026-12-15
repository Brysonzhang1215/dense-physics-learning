"""Offline checks for the joint 30→50 model on synthetic tactile histories."""

import unittest

import torch
from torch import nn

from video_model import VideoTransformer, xyz_patches


class VideoTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.net = VideoTransformer()
        self.x = torch.randn(3, 30, 72)

    def test_patch_order(self):
        # Unique values identify both the channel and the original time index.
        motion = 1 + torch.arange(2 * 72 * 29).reshape(2, 72, 29)
        expected = motion.new_zeros(2, 30, 24, 3)
        expected[:, 1:] = motion.transpose(1, 2).reshape(2, 29, 24, 3)
        patches = xyz_patches(motion)
        self.assertEqual(patches.shape, (2, 24, 6, 15))
        for i in range(6):
            segment = expected[:, 5 * i : 5 * (i + 1)]
            torch.testing.assert_close(
                patches[:, :, i], segment.transpose(1, 2).flatten(2)
            )

    def test_shapes_count_and_persistence(self):
        self.assertEqual(sum(p.numel() for p in self.net.parameters()), 129344)
        seen = []
        hooks = [
            block.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape))
            for block in self.net.blocks
        ]
        pred = self.net.forecast_xyz(self.x)
        for h in hooks:
            h.remove()
        self.assertEqual(seen, [(3, 144, 64)] * 2)
        self.assertEqual(pred.shape, (3, 50, 24, 3))
        last = self.x[:, -1:].expand(-1, 50, -1)
        self.assertTrue(torch.equal(pred.flatten(2), last))
        self.assertTrue(torch.equal(self.net(self.x), last))
        for shape in [(0, 30, 72), (1, 30, 71), (30, 72), (1, 31, 72)]:
            with self.assertRaises(ValueError):
                self.net(torch.zeros(shape))

    @torch.no_grad()
    def test_residual_scaling_and_lead_order(self):
        # Inject known changes independently into the two residual outputs.
        steps = self.x.diff(dim=1)
        rms = (steps.square().mean(1, keepdim=True) + 1e-6).sqrt()
        coeffs = torch.randn(50, 3)
        self.net.readout.bias.copy_(coeffs.flatten())
        self.net.linear.weight[:, -1] = 0.5
        self.net.linear.weight[:, 0] = -0.25
        linear = 0.5 * steps[:, -1:] - 0.25 * steps[:, :1]
        expected = self.x[:, -1:] + linear + rms * coeffs.repeat(1, 24)
        torch.testing.assert_close(self.net(self.x), expected)

    @torch.no_grad()
    def test_readout_regroups_taxels_and_patches(self):
        # Bypass attention and preserve one known coordinate from each patch.
        self.net.blocks = nn.Identity()
        self.net.position.zero_()
        self.net.taxel.zero_()
        self.net.embed.weight.zero_()
        self.net.embed.bias.zero_()
        self.net.embed.weight[0, -1] = 1
        self.net.state.weight.zero_()
        self.net.state.bias.zero_()
        self.net.state.weight[1, 0] = 1
        for i in range(6):
            self.net.readout.weight[3 * i + 2, 64 * i] = 1
        self.net.readout.weight[-3, 1] = 1
        actual = self.net(self.x)
        expected = self.x[:, -1:].expand_as(actual).clone()
        diff = self.x.diff(dim=1)
        expected[:, :6, 2::3] += diff[:, 3::5, 2::3]
        scale = (diff.square().mean(1) + 1e-6).sqrt()
        expected[:, -1, ::3] += scale[:, ::3] * self.x[:, -1, ::3]
        torch.testing.assert_close(actual, expected)

    def test_cross_taxel_and_cross_time_dependence(self):
        # Read only token zero. Its gradient must reach the last taxel's last
        # observed patch via attention, while other batch elements stay isolated.
        with torch.no_grad():
            self.net.readout.weight[0, 0] = 1
        x = self.x.requires_grad_()
        (grad,) = torch.autograd.grad(self.net(x)[0, 0, 0], x)
        self.assertGreater(grad[0, -4:-1, -3:].abs().sum().item(), 0)
        self.assertEqual(grad[1:].abs().sum().item(), 0)

    def test_end_to_end_updates(self):
        opt = torch.optim.AdamW(self.net.parameters(), lr=0.001, weight_decay=0)
        target = self.x[:, -1:] + 0.5 * self.x[:, :1].roll(3, dims=2)
        target = target.expand(-1, 50, -1)
        start = {k: v.detach().clone() for k, v in self.net.named_parameters()}
        losses = []
        for i in range(8):
            opt.zero_grad(set_to_none=True)
            loss = (self.net(self.x) - target).square().mean()
            losses.append(loss.item())
            loss.backward()
            if i == 1:
                for k, v in self.net.named_parameters():
                    self.assertIsNotNone(v.grad, k)
                    self.assertTrue(torch.isfinite(v.grad).all().item(), k)
                    self.assertGreater(v.grad.abs().sum().item(), 0, k)
            opt.step()
        self.assertLess(losses[-1], losses[0] * 0.7)
        for k, v in self.net.named_parameters():
            self.assertFalse(torch.equal(v, start[k]), k)
        restored = VideoTransformer()
        restored.load_state_dict(self.net.state_dict())
        torch.testing.assert_close(self.net(self.x), restored(self.x))


if __name__ == "__main__":
    unittest.main()
