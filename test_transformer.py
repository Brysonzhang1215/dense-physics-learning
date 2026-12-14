import unittest
import torch
from tactile_transformer import TactileTransformer


class TransformerTests(unittest.TestCase):
    def test_long_horizon(self):
        for width, h in [(24, 30), (48, 30), (24, 50), (48, 50)]:
            with self.subTest(width=width, horizon=h):
                model = TactileTransformer(horizon=h, width=width)
                raw = torch.randn(2, 30 + h, 72, requires_grad=True)
                target = raw[:, 30:].detach()
                pred = model(raw[:, :30])
                self.assertEqual(pred.shape, target.shape)
                torch.testing.assert_close(pred, raw[:, 29:30].expand_as(pred))
                (pred - target).square().mean().backward()
                self.assertEqual(raw.grad[:, 30:].abs().max().item(), 0)
                self.assertTrue((model.readout.weight.grad.norm(dim=1) > 0).all())

    def test_learning(self):
        torch.manual_seed(42)
        m = TactileTransformer()
        self.assertEqual(sum(p.numel() for p in m.parameters()), 6900)
        opt = torch.optim.AdamW(m.parameters(), lr=0.001)
        raw = torch.randn(4, 40, 72, requires_grad=True)
        x = raw[:, :30]
        y = raw[:, 30:].detach()
        self.assertTrue(torch.equal(m(x), x[:, -1:].expand_as(y)))
        for step in range(2):
            opt.zero_grad()
            (m(x) - y).square().mean().backward()
            self.assertEqual(raw.grad[:, 30:].abs().max().item(), 0)
            if step:
                for part in m.qkv.weight.grad.chunk(3):
                    self.assertTrue(torch.isfinite(part).all() and part.norm() > 0)
            opt.step()
        self.assertFalse(torch.equal(m(x), m(x, use_attention=False)))
        order = torch.randperm(72)
        torch.testing.assert_close(m(x[:, :, order]), m(x)[:, :, order])
        shift = torch.randn(1, 1, 72)
        torch.testing.assert_close(m(x + shift) - shift, m(x), atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_eval_chunking(self):
        m = TactileTransformer().eval()
        m.readout.weight.normal_(0, 0.01)
        z = torch.randn(257, 30, 72)
        torch.testing.assert_close(m(z)[-1:], m(z[-1:]))
        with self.assertRaises(ValueError):
            m(z[:, :29])


if __name__ == "__main__":
    unittest.main()
