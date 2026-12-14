"""Synthetic, CPU-only checks for T2, T4 and T5."""

import io
import unittest

import torch

from axis_extensions import build_extension, pack_taxels, unpack_taxels
from tactile_transformer import TactileTransformer


COUNTS = {"t2": 12828, "t4": 15252, "t5": 9183}


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_taxel_order_and_inverse(self):
        z = torch.arange(2 * 72 * 6 * 24).reshape(2 * 72, 6, 24)
        grouped = pack_taxels(z)
        self.assertEqual(grouped.shape, (2 * 3 * 6, 24, 24))
        for b in range(2):
            for axis in range(3):
                for t in range(6):
                    row = (3 * b + axis) * 6 + t
                    expected = z[72 * b + axis : 72 * (b + 1) : 3, t]
                    self.assertTrue(torch.equal(grouped[row], expected))
        self.assertTrue(torch.equal(unpack_taxels(grouped), z))

    @torch.no_grad()
    def test_parameters_persistence_and_shared_weights(self):
        x = torch.randn(3, 30, 72)
        for kind, count in COUNTS.items():
            with self.subTest(kind=kind):
                torch.manual_seed(42)
                m = build_extension(kind)
                self.assertEqual(sum(p.numel() for p in m.parameters()), count)
                self.assertTrue(torch.equal(m(x), x[:, -1:].expand_as(x)))
                for invalid in [x[:, :-1], x[:, :, :71], x[:0]]:
                    with self.assertRaises(ValueError):
                        m(invalid)
                torch.manual_seed(42)
                base = TactileTransformer(horizon=30)
                for key, value in base.state_dict().items():
                    if kind != "t5" or not key.startswith("readout."):
                        self.assertTrue(torch.equal(m.state_dict()[key], value), key)
                if kind == "t5":
                    continue
                base.readout.weight.normal_(0, 0.05)
                m.readout.load_state_dict(base.readout.state_dict())
                torch.testing.assert_close(m(x, use_mixing=False), base(x))
                if kind == "t2":
                    # T2 starts as identity even when the output head is active.
                    torch.testing.assert_close(m(x), base(x))
                else:
                    self.assertFalse(torch.equal(m.qkv.weight, m.axis.qkv.weight))
                    self.assertFalse(torch.allclose(m(x), base(x)))

    def test_causality_gradients_and_updates(self):
        raw = torch.randn(2, 60, 72, requires_grad=True)
        for kind in COUNTS:
            with self.subTest(kind=kind):
                m = build_extension(kind)
                before = {k: v.detach().clone() for k, v in m.named_parameters()}
                opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0)
                for step in range(3):
                    raw.grad = None
                    opt.zero_grad()
                    y = m(raw[:, :30])
                    self.assertEqual(y.shape, (2, 30, 72))
                    (y - raw[:, 30:].detach()).square().mean().backward()
                    self.assertFalse(torch.count_nonzero(raw.grad[:, 30:]))
                    # Two steps open the readout and T2 projection.
                    if step == 2:
                        for key, p in m.named_parameters():
                            self.assertIsNotNone(p.grad, key)
                            self.assertTrue(torch.isfinite(p.grad).all(), key)
                            self.assertGreater(p.grad.norm().item(), 0, key)
                    opt.step()
                for key, p in m.named_parameters():
                    self.assertFalse(torch.equal(before[key], p), key)

    @torch.no_grad()
    def test_independence_offsets_and_taxel_permutations(self):
        x = torch.randn(2, 30, 72)
        shift = torch.randn(2, 1, 72)
        # Change one Y trace on the first taxel of the first example.
        other = x.clone()
        other[0, -1, 1] += 3
        perm = (3 * torch.randperm(24)[:, None] + torch.arange(3)).flatten()
        for kind in COUNTS:
            with self.subTest(kind=kind):
                m = build_extension(kind).eval()
                head = m.readout.output if kind == "t5" else m.readout
                head.weight.normal_(0, 0.05)
                if kind == "t2":
                    m.axis.project.weight.normal_(0, 0.1)
                expected = m(x)
                changed = m(other)
                torch.testing.assert_close(
                    m(x + shift) - shift, expected, atol=1e-5, rtol=1e-5
                )
                torch.testing.assert_close(m(x[:, :, perm]), expected[:, :, perm])
                torch.testing.assert_close(changed[1], expected[1])
                torch.testing.assert_close(changed[:, :, ::3], expected[:, :, ::3])
                torch.testing.assert_close(changed[:, :, 2::3], expected[:, :, 2::3])
                if kind == "t2":
                    self.assertFalse(
                        torch.allclose(changed[0, :, 4], expected[0, :, 4])
                    )
                    torch.testing.assert_close(
                        m(other, use_mixing=False)[:, :, 3:],
                        m(x, use_mixing=False)[:, :, 3:],
                    )
                else:
                    torch.testing.assert_close(changed[:, :, 3:], expected[:, :, 3:])

    def test_checkpoint_and_optimizer_resume(self):
        x = torch.randn(1, 30, 72)
        y = torch.randn_like(x)
        for kind in COUNTS:
            with self.subTest(kind=kind):
                m = build_extension(kind)
                opt = torch.optim.AdamW(m.parameters(), lr=0.001)

                def update(model, optimizer):
                    optimizer.zero_grad()
                    (model(x) - y).square().mean().backward()
                    optimizer.step()

                for _ in range(3):
                    update(m, opt)
                buf = io.BytesIO()
                torch.save((m.state_dict(), opt.state_dict()), buf)
                buf.seek(0)
                weights, moments = torch.load(
                    buf, map_location="cpu", weights_only=True
                )
                replay = build_extension(kind)
                replay.load_state_dict(weights)
                resumed = torch.optim.AdamW(replay.parameters(), lr=0.001)
                resumed.load_state_dict(moments)
                torch.testing.assert_close(m(x), replay(x))
                update(m, opt)
                update(replay, resumed)
                torch.testing.assert_close(m(x), replay(x))

    @torch.no_grad()
    def test_gru_rollout_stability_and_shared_readout(self):
        decoder = build_extension("t5").readout
        decoder.output.weight.normal_(0, 0.1)
        tokens = torch.randn(72, 144) * 1000
        states = decoder.rollout(tokens)
        self.assertEqual(states.shape, (30, 72, 16))
        self.assertTrue(torch.isfinite(states).all())
        self.assertLessEqual(states.abs().max().item(), 1.0 + 1e-6)
        # Reconstruct each step with the same weights, receiving no target.
        h = decoder.initial(tokens).tanh().unsqueeze(0)
        predictions = []
        for t in range(30):
            _, h = decoder.transition(torch.ones(1, 72, 1), h)
            torch.testing.assert_close(h[0], states[t])
            predictions.append(decoder.output(h[0]))
        torch.testing.assert_close(decoder(tokens), torch.cat(predictions, dim=1))


if __name__ == "__main__":
    unittest.main()
