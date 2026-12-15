"""CPU-only checks of the regularized model and its training controls."""

import unittest
from unittest.mock import patch

import torch
from torch import nn

import regularized_train as study


class RegularizedTests(unittest.TestCase):
    def test_window_augmentation(self):
        # Infer the permutation and signs from frame 0, then check all 80 frames.
        source = torch.arange(1, 80 * 72 + 1).float().reshape(1, 80, 72).repeat(4, 1, 1)
        x, y = study.augment(
            source[:, :30], source[:, 30:], torch.Generator().manual_seed(42)
        )
        self.assertEqual((x.shape, y.shape), ((4, 30, 72), (4, 50, 72)))
        frames = torch.cat((x, y), 1).reshape(4, 80, 24, 3)
        order = (frames[:, 0, :, 0].abs().long() - 1) // 3
        self.assertFalse(torch.equal(order[0], order[1]))
        self.assertTrue((frames < 0).any())
        for i in range(4):
            torch.testing.assert_close(order[i].sort().values, torch.arange(24))
            expected = source[i].reshape(80, 24, 3)[:, order[i]]
            torch.testing.assert_close(frames[i], expected * frames[i, 0, 0].sign())

    def test_model_and_gradients(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            net = study.model()
            dropout = [
                layer.p for layer in net.modules() if isinstance(layer, nn.Dropout)
            ]
            self.assertEqual(dropout, [0.15] * 5)
            self.assertIsInstance(net.blocks[-1], nn.LayerNorm)
            self.assertFalse(net.blocks[-1].elementwise_affine)
            self.assertEqual(sum(p.numel() for p in net.parameters()), 129344)
            x = torch.randn(2, 30, 72)
            last = x[:, -1:].expand(-1, 50, -1)
            self.assertTrue(torch.equal(net.train()(x), last))
            self.assertTrue(torch.equal(net.eval()(x), last))
            # Open the residual path without fitting any weights.
            nn.init.normal_(net.readout[-1].weight, std=0.01)
            with torch.no_grad():
                a = net(x)
                self.assertTrue(torch.equal(a, net(x)))
                self.assertFalse(torch.equal(a, last))
            b = net.train()(x)
            self.assertEqual(b.shape, (2, 50, 72))
            self.assertFalse(torch.equal(b, net(x)))
            (b - last).square().mean().backward()
            for name, p in net.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all().item(), name)
                self.assertGreater(p.grad.abs().sum().item(), 0, name)

    def test_evaluation_timing_and_partial_batch(self):
        data = torch.arange(82).float()[:, None].expand(82, 72)
        net = study.model()
        with patch.object(study, "BATCH", 2):
            lead = study.evaluate(net, data, torch.arange(3), "cpu")
        self.assertFalse(net.training)
        torch.testing.assert_close(lead, torch.arange(1, 51).double().square())

    def test_probe_is_fixed_without_consuming_training_rng(self):
        ids = 7 + 2 * torch.arange(10000)
        state = torch.get_rng_state()
        selected = study.probe(ids)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(selected, study.probe(ids)))
        self.assertEqual(selected.unique().numel(), 8192)
        self.assertTrue(torch.isin(selected, ids).all().item())

    def test_schedule_and_checkpoint_ties(self):
        rates = [study.schedule(step, 256) for step in range(257)]
        self.assertAlmostEqual(rates[0], 0)
        self.assertAlmostEqual(rates[64], 0.0008)
        self.assertAlmostEqual(rates[160], 0.55 * study.LR)
        self.assertAlmostEqual(rates[-1], 0.1 * study.LR)
        self.assertEqual(rates[:65], sorted(rates[:65]))
        self.assertEqual(rates[64:], sorted(rates[64:], reverse=True))
        curve = [dict(step=i * 128, val_mse=v) for i, v in enumerate([2, 2, 1, 1])]
        self.assertEqual(study.choose(curve[:2])["step"], 0)
        self.assertEqual(study.choose(curve[::-1])["step"], 256)
        with self.assertRaises(ValueError):
            study.choose(curve + [dict(step=512, val_mse=float("nan"))])


if __name__ == "__main__":
    unittest.main()
