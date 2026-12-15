"""Offline checks of the material split, training stages and replay safeguards."""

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


class MaterialProtocolTests(unittest.TestCase):
    @unittest.skipUnless(Path("results/manifest.json").is_file(), "requires manifest")
    def test_frozen_positions_and_surfaces(self):
        manifest = Path("results/manifest.json").read_bytes()
        rows, inner, meta = study.partition(json.loads(manifest))
        self.assertEqual(hashlib.sha256(manifest).hexdigest(), meta["source_manifest"])
        self.assertEqual(
            meta["roles_sha256"],
            "26259ab997df5aa6021551cd43ec71a290f803c9ef6c32cfdb2fb2eb1e2fe043",
        )
        self.assertEqual(
            meta["inner_sha256"],
            "df4321a9ba71efca4509fa268e142764a6f4f26380d9a5404c90e2f069b53e19",
        )
        self.assertEqual((meta["seed"], meta["validation_seed"]), (42, 43))
        self.assertEqual((meta["tolerance_sd"], TOLERANCE), (0.1, 0.1))
        pool = [r for r in rows if r["split"] == "train"]
        self.assertEqual({r["object"] for r in pool}, {"woodBar", "woodBarPaper"})
        self.assertEqual([r["id"] for r in pool], [r["id"] for r in inner])
        fit = [r for r in inner if r["split"] == "train"]
        val = [r for r in inner if r["split"] == "val"]
        self.assertEqual((len(fit), len(val), len(pool)), (925, 100, 1025))
        self.assertEqual(
            [sum(r["n"] - 59 for r in group) for group in (fit, val, pool)],
            [138769, 14837, 153606],
        )
        xy = {study.position(r) for r in fit}
        valid = {study.position(r) for r in val}
        held = set(meta["held_xy"])
        self.assertEqual((len(xy), len(valid), len(held)), (33, 4, 10))
        self.assertEqual(len(xy | valid | held), 47)
        for role in ("wood", "paper", "tape_new"):
            self.assertEqual(
                {study.position(r) for r in rows if r["split"] == role}, held
            )
        poses = {(*study.position(r), r["angle"]) for r in pool}
        self.assertEqual(
            {
                (*study.position(r), r["angle"])
                for r in rows
                if r["split"] == "tape_familiar"
            },
            poses,
        )

    def setUp(self):
        # Two eligible starts per trial, with very different non-training values.
        self.rows = [
            dict(id=str(i), start=61 * i, n=61, split=s)
            for i, s in enumerate(("train", "val", "metal", "train"))
        ]
        self.raw = torch.randn(244, 72, generator=torch.Generator().manual_seed(7))
        self.raw[61:122] += 10
        self.raw[122:183] -= 1000

    @patch.object(run, "D", "cpu")
    def test_scaler_counts_each_training_frame_once(self):
        data, mean, sd, starts, frames = study.training_data(self.raw, self.rows)
        direct = torch.cat((self.raw[:61], self.raw[183:])).double()
        self.assertEqual(frames, 122)
        self.assertEqual(starts.tolist(), [0, 1, 183, 184])
        torch.testing.assert_close(mean, direct.mean(0))
        torch.testing.assert_close(sd, direct.std(0, unbiased=False))
        torch.testing.assert_close(data, (self.raw - mean.float()) / sd.float())

    def test_validation_only_duration_and_refit_provenance(self):
        inner = [r for r in self.rows if r["split"] != "metal"]
        rows = [dict(r, split="train") if r["split"] == "val" else r for r in self.rows]
        meta = dict(roles_sha256=study.digest(rows), inner_sha256=study.digest(inner))
        # The untrained epoch is ineligible. Training prefers epoch 3, validation
        # ties at epochs 2 and 3, so the refit must use exactly two passes.
        losses = iter([4, 0, 3, 2, 2, 1, 1, 1, 4, 3, 2])
        with (
            TemporaryDirectory() as tmp,
            patch.object(study, "OUT", Path(tmp)),
            patch.object(study, "EPOCHS", 3),
            patch.object(study, "D", "cpu"),
            patch.object(run, "D", "cpu"),
            patch.object(study.trainer, "D", "cpu"),
            patch.object(torch.cuda, "get_device_name", return_value="cpu"),
            patch.object(study.trainer, "deadline"),
            patch.object(study.trainer, "sanity"),
            patch.object(
                study.trainer, "one_epoch", wraps=study.trainer.one_epoch
            ) as update,
            patch.object(
                study, "evaluate", side_effect=lambda *_: {"mse": next(losses)}
            ) as score,
            torch.random.fork_rng(devices=[]),
            redirect_stdout(io.StringIO()),
        ):
            chosen = study.stage(self.raw, inner, meta, "selection", 3)
            self.assertEqual(chosen, 2)
            study.stage(self.raw, rows, meta, "refit", chosen)
            fit, val, refit = [0, 1, 183, 184], [61, 62], [0, 1, 61, 62, 183, 184]
            self.assertEqual(
                [call.args[4].tolist() for call in update.call_args_list],
                [fit] * 3 + [refit] * 2,
            )
            self.assertEqual(
                [call.args[1].tolist() for call in score.call_args_list],
                [fit, val] * 4 + [refit] * 3,
            )
            net, data = study.verified_model(self.raw, rows, meta)
            self.assertFalse(net.training)
            direct = torch.cat((self.raw[:122], self.raw[183:])).double()
            sd, mean = torch.std_mean(direct, dim=0, unbiased=False)
            torch.testing.assert_close(data, (self.raw - mean.float()) / sd.float())

            with self.assertRaisesRegex(ValueError, "provenance"):
                study.verified_model(self.raw, rows, dict(meta, roles_sha256="other"))
            with self.assertRaises(AssertionError):
                study.verified_model(self.raw + 1, rows, meta)
            self.check_run_records(rows, meta)

    def check_run_records(self, rows, meta):
        for name, field, value, reason in [
            ("selection/config.json", "inner_sha256", "other", "selection settings"),
            ("refit/config.json", "epochs", 9, "checkpoint settings"),
            ("selection/curve.jsonl", "val", {"mse": 0}, "duration"),
            ("refit/curve.jsonl", "epoch", 0, "refit"),
            ("refit/curve.jsonl", "val", {"mse": 1}, "refit"),
        ]:
            with self.subTest(name=name, field=field):
                path = study.OUT / name
                original = path.read_text()
                if path.suffix == ".json":
                    records = [json.loads(original)]
                    records[0][field] = value
                else:
                    records = list(map(json.loads, original.splitlines()))
                    records[1][field] = value
                path.write_text("".join(json.dumps(r) + "\n" for r in records))
                try:
                    with self.assertRaisesRegex(ValueError, reason):
                        study.verified_model(self.raw, rows, meta)
                finally:
                    path.write_text(original)
