"""Controlled 30-step cross-axis and state-conditioning tests."""

import io
import unittest

import torch

from axis_models import build_variant, pack_axes, unpack_axes
from tactile_transformer import TactileTransformer


class AxisModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_axis_order_and_round_trip(self):
        z = torch.arange(2 * 72 * 6 * 24).view(2 * 72, 6, 24)
        packed = pack_axes(z)
        self.assertEqual(packed.shape, (2 * 24 * 6, 3, 24))
        for b, taxel, patch in ((0, 0, 0), (0, 23, 5), (1, 7, 3), (1, 23, 5)):
            row = (b * 24 + taxel) * 6 + patch
            start = b * 72 + taxel * 3
            self.assertTrue(torch.equal(packed[row], z[start : start + 3, patch]))
        self.assertTrue(torch.equal(unpack_axes(packed), z))

    def test_parameters_persistence_and_equivalence(self):
        x = torch.randn(2, 30, 72)
        for kind, count in (("t1", 12828), ("t3", 10428), ("t13", 12876)):
            with self.subTest(model=kind):
                torch.manual_seed(42)
                model = build_variant(kind)
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                self.assertTrue(torch.equal(model(x), x[:, -1:].expand_as(x)))
                with self.assertRaises(ValueError):
                    model(torch.randn(1, 60, 72))
                torch.manual_seed(42)
                baseline = TactileTransformer(horizon=30)
                original = baseline.state_dict()
                for k, v in model.state_dict().items():
                    if k in original:
                        self.assertTrue(torch.equal(v, original[k]), k)
                with torch.no_grad():
                    baseline.readout.weight.normal_(0, 0.02)
                    model.readout.load_state_dict(baseline.readout.state_dict())
                    # Mixing with a zero projection is an identity, even for
                    # a nonzero output head. Disabling T3 removes its state term.
                    torch.testing.assert_close(model(x, use_state=False), baseline(x))
                    torch.testing.assert_close(
                        model(x, use_mixing=False, use_state=False), baseline(x)
                    )

    def test_causality_and_new_parameters_update(self):
        for kind in ("t1", "t3", "t13"):
            with self.subTest(model=kind):
                model = build_variant(kind)
                raw = torch.randn(2, 60, 72, requires_grad=True)
                opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
                additions = {
                    name: p
                    for name, p in model.named_parameters()
                    if name.startswith(("axis.", "state."))
                }
                original = {name: p.detach().clone() for name, p in additions.items()}
                # The first update opens the readout. The second opens the
                # axis projection, allowing Q/K/V gradients on the third.
                for step in range(3):
                    opt.zero_grad()
                    raw.grad = None
                    y = model(raw[:, :30])
                    self.assertEqual(y.shape, (2, 30, 72))
                    (y - raw[:, 30:].detach()).square().mean().backward()
                    self.assertFalse(torch.count_nonzero(raw.grad[:, 30:]))
                    if step == 2:
                        for name, p in additions.items():
                            self.assertTrue(torch.isfinite(p.grad).all(), name)
                            self.assertGreater(p.grad.norm().item(), 0, name)
                        if model.axis is not None:
                            for grad in model.axis.qkv.weight.grad.chunk(3):
                                self.assertGreater(grad.norm().item(), 0)
                    opt.step()
                for name, p in additions.items():
                    self.assertFalse(torch.equal(p, original[name]), name)
                x = raw[:, :30].detach()
                if model.state is not None:
                    self.assertFalse(torch.equal(model(x), model(x, use_state=False)))
                if model.axis is not None:
                    self.assertFalse(torch.equal(model(x), model(x, use_mixing=False)))

    @torch.no_grad()
    def test_offset_and_batch_controls(self):
        x = torch.randn(2, 30, 72)
        shift = torch.randn(2, 1, 72)
        for kind in ("t1", "t3"):
            model = build_variant(kind).eval()
            model.readout.weight.normal_(0, 0.05)
            if model.axis is not None:
                model.axis.project.weight.normal_(0, 0.1)
            torch.testing.assert_close(
                model(x + shift, use_state=False) - shift,
                model(x, use_state=False),
                atol=1e-5,
                rtol=1e-5,
            )
            if kind == "t3":
                self.assertFalse(torch.allclose(model(x + shift) - shift, model(x)))
            perturbed = x.clone()
            perturbed[:, -1, 1] += 5
            # A change in taxel zero's Y cannot affect a different taxel.
            torch.testing.assert_close(model(perturbed)[:, :, 3:], model(x)[:, :, 3:])
            if kind == "t3":
                torch.testing.assert_close(model(perturbed)[:, :, 0], model(x)[:, :, 0])
            else:
                self.assertFalse(
                    torch.allclose(model(perturbed)[:, :, 0], model(x)[:, :, 0])
                )
                large = torch.randn(257, 30, 72)
                torch.testing.assert_close(model(large)[-1:], model(large[-1:]))

    def test_synthetic_cross_axis_dependence(self):
        model = build_variant("t1")
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)

        def sample():
            x = torch.zeros(1, 30, 24, 3)
            # X histories are identical. Only the matching Y slope identifies
            # the correct signed X change. Reassign signs across taxels each time.
            signs = torch.tensor([1.0, -1.0]).repeat(12)[torch.randperm(24)]
            x[:, :, :, 0] = torch.arange(30)[:, None]
            x[:, :, :, 1] = torch.arange(30)[:, None] * signs
            return x.flatten(2), signs

        def loss(x, signs, mix=True):
            change = model(x, use_mixing=mix)[:, :, ::3] - x[:, -1:, ::3]
            return (change - signs).square().mean()

        for _ in range(40):
            opt.zero_grad()
            loss(*sample()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        x, signs = sample()
        self.assertLess(loss(x, signs).item(), 0.05)
        self.assertGreater(loss(x, signs, mix=False).item(), 0.99)

    def test_cpu_checkpoint_replay_and_resume(self):
        x, y = torch.randn(2, 2, 30, 72)
        for kind in ("t1", "t3"):
            model = build_variant(kind)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)

            def update(net, optimizer):
                optimizer.zero_grad()
                (net(x) - y).square().mean().backward()
                optimizer.step()

            for _ in range(3):
                update(model, opt)
            buf = io.BytesIO()
            torch.save((model.state_dict(), opt.state_dict()), buf)
            buf.seek(0)
            weights, moments = torch.load(buf, map_location="cpu", weights_only=True)
            replay = build_variant(kind)
            replay.load_state_dict(weights)
            replay_opt = torch.optim.AdamW(replay.parameters(), lr=0.001)
            replay_opt.load_state_dict(moments)
            torch.testing.assert_close(replay(x), model(x))
            update(model, opt)
            update(replay, replay_opt)
            torch.testing.assert_close(replay(x), model(x))


if __name__ == "__main__":
    unittest.main()
