"""CPU-only 30→50 model checks, including portable replay across both horizons."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import axis_weights
from debug_models import build


COUNTS = dict(
    transformer=13860,
    shared=10780,
    t1=16308,
    t2=16308,
    t3=13908,
    t13=16356,
    t4=18732,
    t5=9763,
)


def make(kind, horizon=50):
    return build(kind, 30, horizon, 64 if kind == "shared" else 24)


class Axis50Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_counts_persistence_and_finite_updates(self):
        raw = torch.randn(2, 80, 72, requires_grad=True)
        for kind, n in COUNTS.items():
            with self.subTest(kind=kind):
                net = make(kind)
                self.assertEqual(sum(p.numel() for p in net.parameters()), n)
                opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0)
                before = {k: p.detach().clone() for k, p in net.named_parameters()}
                # Open the readout, then any zero-initialised mixing projection.
                for step in range(3):
                    opt.zero_grad()
                    raw.grad = None
                    y = net(raw[:, :30])
                    self.assertEqual(y.shape, (2, 50, 72))
                    if step == 0:
                        self.assertTrue(torch.equal(y, raw[:, 29:30].expand_as(y)))
                    (y - raw[:, 30:].detach()).square().mean().backward()
                    self.assertFalse(torch.count_nonzero(raw.grad[:, 30:]))
                    if step == 2:
                        for k, p in net.named_parameters():
                            self.assertIsNotNone(p.grad, k)
                            self.assertTrue(torch.isfinite(p.grad).all(), k)
                            self.assertGreater(p.grad.norm().item(), 0, k)
                    opt.step()
                for k, p in net.named_parameters():
                    self.assertFalse(torch.equal(before[k], p), k)

    @torch.no_grad()
    def test_mixing_and_state_at_frame_50(self):
        x = torch.randn(2, 30, 72)
        perturbed = x.clone()
        perturbed[0, -1, 1] += 4  # First taxel, axis Y.
        for kind in ("t1", "t2", "t3", "t13"):
            with self.subTest(kind=kind):
                model = make(kind)
                model.readout.weight.normal_(0, 0.05)
                if model.axis is not None:
                    model.axis.project.weight.normal_(0, 0.1)
                target = model(x)
                actual = model(perturbed)
                torch.testing.assert_close(actual[1], target[1])
                for j in (0, 4):
                    # X on this taxel can respond to Y with T1. Y on the
                    # next taxel can respond to Y with T2.
                    linked = kind in ("t1", "t13") if j == 0 else kind == "t2"
                    self.assertEqual(
                        not torch.isclose(actual[0, -1, j], target[0, -1, j]).item(),
                        linked,
                    )
                torch.testing.assert_close(
                    model(perturbed, use_mixing=False)[:, :, [0, 4]],
                    model(x, use_mixing=False)[:, :, [0, 4]],
                )
                self.assertEqual(
                    not torch.equal(target, model(x, use_state=False)),
                    kind in ("t3", "t13"),
                )

    @torch.no_grad()
    def test_first_30_leads_match_truncated_weights(self):
        # A 50-step rollout must not need later targets, or feed them back
        # into the first 30 steps. Copy the common outputs to the 30-step net.
        x = torch.randn(2, 30, 72)
        for kind in COUNTS:
            with self.subTest(kind=kind):
                long = make(kind)
                short = make(kind, 30)
                for p in long.parameters():
                    p.normal_(0, 0.1)
                state = long.state_dict()
                old = short.state_dict()
                for k, v in state.items():
                    if v.shape != old[k].shape:
                        self.assertEqual((v.shape[0], old[k].shape[0]), (50, 30))
                        state[k] = v[:30]
                short.load_state_dict(state)
                torch.testing.assert_close(long(x)[:, :30], short(x))
                if kind == "t5":
                    states = long.readout.rollout(torch.randn(72, 144) * 1e3)
                    self.assertEqual(states.shape, (50, 72, 16))
                    self.assertLessEqual(states.abs().max().item(), 1 + 1e-6)

    def test_checkpoint_resume_and_portable_replay(self):
        x, future = torch.randn(2, 30, 72), torch.randn(2, 50, 72)
        mu, sd = torch.randn(72), 1 + torch.rand(72)

        def update(m, opt):
            opt.zero_grad()
            (m(x) - future).square().mean().backward()
            opt.step()

        with (
            TemporaryDirectory() as tmp,
            patch.object(axis_weights, "MODELS50", Path(tmp) / "long"),
            patch.object(axis_weights, "MODELS", Path(tmp) / "short"),
        ):
            for kind in ("t13", "t5"):
                with self.subTest(kind=kind):
                    net = make(kind)
                    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
                    for _ in range(3):
                        update(net, opt)
                    src = Path(tmp) / "selected.pt"
                    torch.save(
                        dict(
                            config=dict(kind=kind, i=30, h=50, width=24),
                            epoch=3,
                            model=net.state_dict(),
                            optimizer=opt.state_dict(),
                            mean=mu,
                            sd=sd,
                        ),
                        src,
                    )
                    with self.assertRaises(ValueError):
                        axis_weights.export_checkpoint(src, kind)
                    self.assertFalse(axis_weights.MODELS.exists())
                    axis_weights.export_checkpoint(src, kind, horizon=50)
                    predict = axis_weights.load_forecaster(kind, horizon=50)
                    raw = x * sd + mu
                    with torch.no_grad():
                        expected = net((raw - mu) / sd) * sd + mu
                    np.testing.assert_allclose(predict(raw), expected.numpy())
                    np.testing.assert_allclose(
                        predict(raw[0]), expected[0].numpy(), atol=1e-5
                    )
                    with self.assertRaises(ValueError):
                        predict(future)
                    saved = torch.load(src, map_location="cpu", weights_only=True)
                    clone = make(kind)
                    clone.load_state_dict(saved["model"])
                    resumed = torch.optim.AdamW(clone.parameters(), lr=1e-3)
                    resumed.load_state_dict(saved["optimizer"])
                    update(net, opt)
                    update(clone, resumed)
                    torch.testing.assert_close(net(x), clone(x))

    def test_invalid_experiment_shapes(self):
        for kind in ("t1", "t2", "t3", "t4", "t5", "t13"):
            for args in [(30, 40, 24), (50, 50, 24), (30, 50, 48)]:
                with self.assertRaises(ValueError):
                    build(kind, *args)
        with self.assertRaises(ValueError):
            axis_weights.model_dir(40)


if __name__ == "__main__":
    unittest.main()
