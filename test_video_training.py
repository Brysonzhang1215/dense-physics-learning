"""Small independent checks of issue 5 training, replay and paired scoring."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import video_score as score
import video_train as study

MANIFEST = Path("results/manifest.json")


class ProtocolTests(unittest.TestCase):
    @unittest.skipUnless(MANIFEST.is_file(), "requires the frozen trial manifest")
    def test_paired_seeds_and_provenance(self):
        _, meta = study.protocol.partition(json.loads(MANIFEST.read_text()))
        self.assertEqual(meta["roles_sha256"], study.SPLIT)
        self.assertEqual(
            [
                meta["counts"][k]["windows"]
                for k in ("train", "val", "positions", "tape")
            ],
            [318303, 14414, 44246, 50827],
        )
        names = {f"{k}_{s}" for k in ("t13", "video") for s in (42, 43, 44)}
        self.assertEqual(set(study.NAMES), names)
        self.assertEqual(set(study.JOBS), names - {"t13_42"})
        with self.assertRaises(ValueError):
            study.fit("t13_42")
        for name in names:
            cfg = study.settings(meta, name)
            kind, seed = name.split("_")
            self.assertEqual((cfg["kind"], cfg["seed"]), (kind, int(seed)))
            self.assertEqual(cfg["params"], 129344 if kind == "video" else 16356)
            for key in (
                "roles_sha256",
                "source_manifest",
                "i",
                "h",
                "lr",
                "optimizer",
                "weight_decay",
                "clip",
                "epochs",
                "patience",
                "batch",
                "counts",
            ):
                self.assertEqual(cfg[key], meta[key])
        with self.assertRaises(ValueError):
            study.settings(dict(meta, roles_sha256="other"), "video_43")
        with self.assertRaises(ValueError):
            study.settings(meta, "video_45")

    @unittest.skipUnless(
        MANIFEST.is_file() and study.paths("t13_42")[1].is_file(),
        "requires the original issue 4 checkpoint and manifest",
    )
    def test_reused_selection(self):
        _, meta = study.protocol.partition(json.loads(MANIFEST.read_text()))
        folder, path = study.paths("t13_42")
        self.assertEqual(study.sha(path), study.PRIOR_SHA)
        prior = study.load_selection(path)
        cfg = prior["config"]
        self.assertEqual(cfg, json.loads((folder / "config.json").read_text()))
        self.assertEqual(study.settings(meta, "t13_42"), meta)
        for k, v in meta.items():
            self.assertEqual(cfg[k], v)
        self.assertEqual(prior["epoch"], 5)
        study.verify_history(study.history("t13_42"), prior["epoch"], cfg)

    def test_validation_ties_patience_and_partial_batch(self):
        cfg = dict(counts={"train": {"windows": 257}}, batch=256, patience=2, epochs=30)
        # Initialisation is ineligible. Training keeps improving after validation ties.
        history = [
            dict(
                epoch=i,
                step=2 * i,
                examples=257,
                updates=2,
                best_epoch=best,
                train=dict(mse=5 - i),
                val=dict(mse=v, lead_mse=[v] * 50),
            )
            for i, (best, v) in enumerate([(0, 0), (1, 3), (2, 1), (2, 1), (2, 2)])
        ]
        study.verify_history(history, 2, cfg)
        study.verify_history(history[:4], 2, dict(cfg, epochs=3))
        for curve, chosen in (
            (history[:-1], 2),
            (history, 3),
            (history + [dict(history[-1], step=10, epoch=5)], 2),
            (history[0:1] + history[2:], 2),
            (history[:-1] + [dict(history[-1], examples=256)], 2),
            (history[:-1] + [dict(history[-1], updates=1)], 2),
            (history[:-1] + [dict(history[-1], best_epoch=3)], 2),
            (history[:-1] + [dict(history[-1], train=dict(mse=float("nan")))], 2),
        ):
            with self.assertRaises(ValueError):
                study.verify_history(curve, chosen, cfg)

    def test_small_fit_and_frozen_replay(self):
        # Two stride-one training windows and one disjoint validation window.
        data = torch.randn((161, 72), generator=torch.Generator().manual_seed(17))
        mu = data[:81].double().mean(0)
        sd = data[:81].double().std(0, unbiased=False)
        data = (data - mu.float()) / sd.float()
        train = torch.tensor([0, 1])
        val = torch.tensor([81])
        meta = dict(
            roles_sha256=study.SPLIT,
            epochs=1,
            patience=10,
            batch=256,
            lr=0.001,
            weight_decay=0.0001,
            tolerance_sd=0.1,
            counts={"train": {"windows": 2}},
        )
        args = (meta, data, mu, sd, val)
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(study, "ROOT", Path(temp)),
            patch.object(study, "D", "cpu"),
            patch.object(study.trainer, "D", "cpu"),
            patch.object(study.trainer, "ROOT", Path(temp)),
            patch.object(study.trainer, "RATE", 0.0),
            patch.object(study.trainer, "deadline"),
            patch.object(study, "sanity"),
            patch.object(
                study, "preflight", return_value=([], meta, data, mu, sd, train, val)
            ),
            contextlib.redirect_stdout(io.StringIO()),
            torch.random.fork_rng(devices=[]),
        ):
            for name in ("video_43", "t13_43"):
                study.fit(name)
                net, info = study.restore(name, *args)
                self.assertFalse(net.training)
                self.assertEqual((info["epoch"], info["updates"]), (1, 1))
                self.assertNotEqual(
                    info["validation_mse"], study.history(name)[0]["val"]["mse"]
                )
                with self.assertRaises(AssertionError):
                    study.restore(name, meta, data, mu, sd + 1, val)
                changed = data.clone()
                changed[-1] += 100  # Only the final validation lead changes.
                with self.assertRaises(AssertionError):
                    study.restore(name, meta, changed, mu, sd, val)
                with self.assertRaises(ValueError):
                    study.restore(name, dict(meta, lr=0.1), *args[1:])


class ScoreTests(unittest.TestCase):
    def test_inclusive_tolerances_and_nonfinite(self):
        self.assertEqual(study.TOLERANCES, (0.05, 0.10))
        errors = torch.zeros(1, 50, 72, dtype=torch.double)
        errors[0, -1, :6] = torch.tensor(
            [-0.05, 0.05, -0.10, 0.10, np.nextafter(0.05, 1), np.nextafter(0.10, 1)],
            dtype=torch.double,
        )
        sse, primary, reference = score.totals(errors)
        self.assertEqual((primary[-1], reference[-1]), (68, 71))
        np.testing.assert_array_equal(primary[:-1], 72)
        self.assertAlmostEqual(sse[-1], float(errors.square().sum()))
        errors[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            score.totals(errors)

    def test_disjoint_windows_and_raw_xyz(self):
        rows = [
            dict(split="positions", start=0, n=81, id="P"),
            dict(split="exclude_tape", start=81, n=80, id="X"),
            dict(split="tape", start=161, n=80, id="T"),
        ]
        data = torch.cat(
            [
                torch.arange(81).float(),
                torch.full((80,), 9999.0),
                -torch.arange(80).float(),
            ]
        )[:, None].expand(-1, 72)
        mu, sd = torch.arange(72).double(), torch.arange(1, 73).double()
        raw = (data * sd + mu).numpy()
        ts = np.arange(len(data)) * 10.0
        examples = [
            dict(
                condition="positions",
                trial="P",
                start_in_trial=1,
                start=1,
                taxel=2,
                id="A",
            )
        ]

        def ramp(x):
            return x[:, -1:] + torch.arange(1, 51)[None, :, None]

        def measure(model, condition):
            return score.condition_scores(
                model, data, rows, condition, examples, ts, sd, mu, raw
            )

        with patch.dict(
            score.protocol.COUNTS, {"positions": (1, 81, 2), "tape": (1, 80, 1)}
        ):
            a = measure(ramp, "positions")
            b = measure(ramp, "tape")
            last = measure(None, "positions")
        self.assertEqual((a["windows"], b["windows"]), (2, 1))
        self.assertEqual(a["hits005"], [144] * 50)
        self.assertEqual(b["hits010"], [0] * 50)
        self.assertEqual((a["sse"][-1], b["sse"][-1]), (0, 72 * 100**2))
        self.assertEqual(last["sse"][-1], 144 * 50**2)
        self.assertEqual(b["traces"], {})
        np.testing.assert_array_equal(a["median_ms"], np.arange(1, 51) * 10)
        np.testing.assert_array_equal(a["traces"]["A"]["forecast"], raw[31:81, 3:6])
        np.testing.assert_array_equal(last["traces"]["A"]["actual"], raw[1:81, 3:6])
        np.testing.assert_array_equal(
            last["traces"]["A"]["forecast"], np.tile(raw[30, 3:6], (50, 1))
        )


if __name__ == "__main__":
    unittest.main()
