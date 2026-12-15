"""Offline tests of the five-object 30→50 split, scaler and checkpoint replay."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import material_axis as study
from material_axis_eval import TOLERANCE
import run


MANIFEST = Path("results/manifest.json")
FIVE = {"woodBar", "woodBarPaper", "brush", "cokeCan", "pringlesCan"}


@unittest.skipUnless(MANIFEST.is_file(), "requires trial manifest")
class FrozenRolesTests(unittest.TestCase):
    def setUp(self):
        self.source = json.loads(MANIFEST.read_bytes())
        self.rows, self.meta = study.partition(self.source)

    @patch.object(run, "D", "cpu")
    def test_exact_inventory_and_stride_one_starts(self):
        self.assertEqual(
            hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
            self.meta["source_manifest"],
        )
        self.assertEqual(
            self.meta["roles_sha256"],
            "87d20d405a3ed0639bd52658a077d70dc4f1c729b406a23a0181098a7690788c",
        )
        self.assertEqual((self.meta["tolerance_sd"], TOLERANCE), (0.1, 0.1))
        self.assertEqual(
            (self.meta["seed"], self.meta["patience"], self.meta["epochs"]),
            (42, 10, 30),
        )
        self.assertEqual(
            (self.meta["i"], self.meta["h"], self.meta["params"]), (30, 50, 16356)
        )
        for role, trials, frames, windows in [
            ("train", 2435, 510668, 318303),
            ("val", 110, 23104, 14414),
            ("positions", 340, 71106, 44246),
            ("tape", 390, 81637, 50827),
            ("exclude_tape", 140, 29351, 18291),
            ("exclude_metal", 340, 71082, 44222),
        ]:
            with self.subTest(role=role):
                rows = [r for r in self.rows if r["split"] == role]
                self.assertEqual(
                    (len(rows), sum(r["n"] for r in rows)), (trials, frames)
                )
                idx = run.starts(rows, [role], 30, 50)
                self.assertEqual(len(idx), windows)
                expected = [r["start"] + i for r in rows for i in range(r["n"] - 79)]
                self.assertTrue(torch.equal(idx, torch.tensor(expected)))

    def test_grouped_validation_and_exact_tape_poses(self):
        groups = {}
        for role, n in (("train", 160), ("val", 8), ("positions", 14)):
            rows = [r for r in self.rows if r["split"] == role]
            self.assertEqual({r["object"] for r in rows}, FIVE)
            groups[role] = {
                (
                    "wood" if r["object"].startswith("wood") else r["object"],
                    r["x"],
                    r["y"],
                )
                for r in rows
            }
            self.assertEqual(len(groups[role]), n)
        self.assertEqual(len(set.union(*groups.values())), 160 + 8 + 14)
        self.assertEqual(
            {r["id"] for r in self.rows if r["split"] == "val"},
            {
                r["id"]
                for r in self.source
                if r["split"] == "val" and r["object"] in FIVE
            },
        )
        self.assertTrue(
            all(
                (r["object"] == "metalBar") == (r["split"] == "exclude_metal")
                for r in self.rows
            )
        )

        def poses(obj, role):
            return [
                (r["x"], r["y"], r["angle"])
                for r in self.rows
                if r["object"] == obj and r["split"] == role
            ]

        trained = set(poses("woodBar", "train"))
        self.assertEqual(len(trained), 39)
        self.assertEqual(trained, set(poses("woodBarPaper", "train")))
        self.assertEqual(trained, set(poses("woodBarTape", "tape")))
        excluded = poses("woodBarTape", "exclude_tape")
        self.assertTrue(trained.isdisjoint(excluded))
        self.assertEqual(len(excluded), 140)
        for role, n in (("positions", 120), ("val", 20)):
            held = set(poses("woodBar", role))
            self.assertEqual(sum(p in held for p in excluded), n)


class SyntheticFitTests(unittest.TestCase):
    def setUp(self):
        roles = (
            "train",
            "val",
            "positions",
            "tape",
            "exclude_metal",
            "exclude_tape",
            "train",
        )
        self.rows = [
            dict(id=str(i), start=81 * i, n=81, split=s) for i, s in enumerate(roles)
        ]
        self.raw = torch.randn(
            81 * len(roles), 72, generator=torch.Generator().manual_seed(7)
        )
        self.raw[81:-81] += 10
        self.meta = dict(roles_sha256=study.digest(self.rows), i=30, h=50)
        self.counts = {"train": (2, 162, 4), "val": (1, 81, 2)}

    @patch.object(run, "D", "cpu")
    def test_training_only_scaler_and_starts(self):
        with (
            patch.object(
                study,
                "load",
                return_value=(self.raw, self.rows, study.trainer.MANIFEST),
            ),
            patch.object(study, "partition", return_value=(self.rows, self.meta)),
            patch.object(study, "COUNTS", self.counts),
        ):
            _, _, data, mu, sd, train, val = study.preflight()
        self.assertEqual(train.tolist(), [0, 1, 486, 487])
        self.assertEqual(val.tolist(), [81, 82])
        frames = torch.cat((self.raw[:81], self.raw[-81:])).double()
        torch.testing.assert_close(mu, frames.mean(0))
        torch.testing.assert_close(sd, frames.std(0, unbiased=False))
        torch.testing.assert_close(data, (self.raw - mu.float()) / sd.float())

    @patch.object(run, "D", "cpu")
    def test_earliest_validation_minimum_and_replay(self):
        data, mu, sd = run.scale(self.raw, self.rows, ["train"])
        train, val = torch.tensor([0, 1, 486, 487]), torch.tensor([81, 82])
        inputs = (self.rows, self.meta.copy(), data, mu, sd, train, val)
        # Keep real per-lead replay scores. Control only the aggregate losses.
        # Epoch zero is ineligible. Validation ties at 2 and 3, training prefers 4.
        losses = iter([5, 0, 4, 2, 3, 1, 2, 1, 1, 3])

        def controlled(*args):
            return dict(run.evaluate(*args), mse=next(losses))

        with (
            TemporaryDirectory() as tmp,
            patch.multiple(
                study, OUT=Path(tmp), COUNTS=self.counts, PATIENCE=2, D="cpu"
            ),
            patch.multiple(study.trainer, D="cpu", ROOT=Path(tmp), RATE=0),
            torch.random.fork_rng(devices=[]),
        ):
            # Only the entry guard and device label need a GPU. Trainer runs on CPU.
            with (
                patch.object(study, "D", "cuda"),
                patch.object(torch.cuda, "get_device_name", return_value="cpu"),
                patch.dict("os.environ", GPU_RATE="0", STOP_AT="inf"),
                patch.object(study, "preflight", return_value=inputs),
                patch.object(study.trainer, "sanity"),
                patch.object(
                    study.trainer, "one_epoch", wraps=study.trainer.one_epoch
                ) as update,
                patch.object(study, "evaluate", side_effect=controlled) as score,
                redirect_stdout(io.StringIO()),
            ):
                study.train()
            self.assertEqual(
                [c.args[4].tolist() for c in update.call_args_list],
                [train.tolist()] * 4,
            )
            self.assertEqual(
                [c.args[1].tolist() for c in score.call_args_list],
                [train.tolist(), val.tolist()] * 5,
            )
            ck = study.load_selection(study.OUT / "material_t13.npz")
            self.assertEqual(ck["epoch"], 2)
            net = study.verified_model(self.meta, data, mu, sd, val)
            self.assertFalse(net.training)
            with self.assertRaisesRegex(ValueError, "provenance"):
                study.verified_model(
                    dict(self.meta, roles_sha256="other"), data, mu, sd, val
                )
            with self.assertRaises(AssertionError):
                study.verified_model(self.meta, data, mu + 1, sd, val)
            with self.assertRaises(AssertionError):
                study.verified_model(self.meta, data, mu, sd * 2, val)
            with self.assertRaises(AssertionError):
                study.verified_model(self.meta, data, mu, sd, train)
            curve = study.OUT / "fit/curve.jsonl"
            records = list(map(json.loads, curve.read_text().splitlines()))
            records[1]["val"]["mse"] = 0
            curve.write_text("".join(json.dumps(r) + "\n" for r in records))
            with self.assertRaisesRegex(ValueError, "selection"):
                study.verified_model(self.meta, data, mu, sd, val)
