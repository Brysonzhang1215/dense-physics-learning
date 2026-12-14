import unittest
import torch
import numpy as np
import run as r


class Tests(unittest.TestCase):
    def test_integrity(self):
        raw, rows, _ = r.load()
        data, mu, sd = r.scale(raw, rows, ["train"])
        torch.testing.assert_close(data * sd.float() + mu.float(), raw)
        changed = raw.clone()
        changed[r.starts(rows, ["A", "B", "val"], 1, 0)] += 10000
        self.assertTrue(torch.equal(mu, r.scale(changed, rows, ["train"])[1]))
        for i, h in [*r.CONFIG.values(), (30, 30), (30, 50)]:
            ends = torch.tensor([q["start"] + q["n"] for q in rows], device=r.D)
            for split in ("train", "val", "A", "B"):
                a = r.starts(rows, [split], i, h)
                self.assertTrue(
                    torch.equal(
                        torch.bucketize(a, ends, right=True),
                        torch.bucketize(a + i + h - 1, ends, right=True),
                    )
                )

    def test_alignment(self):
        data = torch.arange(180.0).view(-1, 1).expand(-1, 72)
        for i, h in [*r.CONFIG.values(), (30, 30), (30, 50)]:
            x, y = r.batch(data, torch.tensor([0, 75, len(data) - i - h]), i, h)
            self.assertTrue(torch.equal(y[:, 0], x[:, -1] + 1))
            self.assertTrue(torch.equal(r.persistence(x, h), x[:, -1:].repeat(1, h, 1)))
            self.assertTrue(torch.equal(r.velocity(x, h), y))
            e = y / 50
            self.assertAlmostEqual(
                r.summary(r.metrics(e[:1]) + r.metrics(e[1:]), 3)["mse"],
                e.square().mean().item(),
                places=5,
            )
            m = r.Model(h)
            self.assertEqual(m(x).shape, y.shape)
            self.assertEqual(sum(p.numel() for p in m.parameters()), 103496)

    def test_channels(self):
        from audit import flatten

        a = np.arange(144).reshape(2, 24, 3)
        for j in range(24):
            np.testing.assert_array_equal(flatten(a)[:, 3 * j : 3 * j + 3], a[:, j])


if __name__ == "__main__":
    unittest.main()
