import tempfile
import unittest
from pathlib import Path
import torch
from grasp_context import features, context_table, lag_loss, lag_scales
from grasp_study import evaluate, verify
from transfer_channel import ChannelTransformer
from video_train import save, sha
from run import write


class GraspTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.randn(2, 30, 72)
        self.row = dict(
            object="woodBar", x=75, y=10, angle=90, start=0, n=81, split="train"
        )

    def test_coordinates(self):
        v = features(self.row)
        self.assertEqual(v[:7], (1.24, 0.5, 1.5, 0.4, 0.5, 0.2, 1.0))
        self.assertAlmostEqual(v[7], 0)
        self.assertEqual(v, features(dict(self.row, object="woodBarTape")))
        self.assertRaises(ValueError, features, dict(self.row, angle=float("nan")))

    def test_index(self):
        rows = [
            self.row,
            dict(self.row, start=81, x=30),
            dict(self.row, start=162, split="tape"),
        ]
        data = torch.arange(243.0).view(-1, 1)
        table = context_table(rows, data, {"train"})
        torch.testing.assert_close(
            table[[82, 0, 81, 1], 4], torch.tensor([0.2, 0.5, 0.2, 0.5])
        )
        self.assertTrue(table[[2, 162]].isnan().all())
        a = lag_scales(data, torch.tensor([0, 1, 81, 82]))
        data[162:] = 99999
        self.assertEqual(a, lag_scales(data, torch.tensor([0, 1, 81, 82])))
        torch.testing.assert_close(
            torch.tensor(a), torch.tensor([858.5, 858.5 / 25, 8.585])
        )

    def test_anchored_difference(self):
        e = torch.ones(2, 50, 72, requires_grad=True)
        loss = lag_loss(e, [1.0, 1.0, 1.0])
        self.assertAlmostEqual(loss.item(), 0.3 / 50 + 0.2 / 46 + 0.1 / 41)
        loss.backward()
        self.assertTrue(torch.isfinite(e.grad).all())
        self.assertEqual(lag_loss(e * 0, [1.0, 1.0, 1.0]).item(), 0)

    def test_context_and_gradients(self):
        net = ChannelTransformer(physics=True).eval()
        c = torch.randn(2, 8, requires_grad=True)
        self.assertRaises(ValueError, net, self.x)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 36828)
        torch.testing.assert_close(net(self.x, c), self.x[:, -1:].expand(-1, 50, -1))
        with torch.no_grad():
            net.readout.weight.normal_(std=0.1)
        y = net(self.x, c)
        y[0, :, 0].square().mean().backward()
        self.assertTrue((c.grad[0].abs() > 0).all())
        self.assertEqual(c.grad[1].abs().sum(), 0)
        self.assertGreater(net.physics[0].weight.grad.norm(), 0)

    def test_replay(self):
        net = ChannelTransformer(physics=True).eval()
        cfg = dict(
            experiment="combined_42", seed=42, physics=True, lag_scales=[1, 2, 3]
        )
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "combined_42"
            out.mkdir()
            path = out / "selected.npz"
            save(path, net, cfg, 0, torch.zeros(72), torch.ones(72))
            write(out / "selection.json", dict(sha256=sha(path)))
            net.load_state_dict(verify(out, "combined", 42)["model"])
            data = torch.randn(81, 72)
            result = evaluate(
                net,
                data,
                torch.tensor([0, 1]),
                context_table([self.row], data, {"train"}),
            )
            self.assertAlmostEqual(result["mse"], result["persistence_mse"])
            self.assertEqual(result["late_rms_ratio"], 0)
            self.assertIsNone(result["late_cosine"])
