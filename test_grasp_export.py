"""Tests for locking validation choices, late-change indexing and the paired gallery."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import grasp_export
import grasp_study
from run import write


class ReportTests(unittest.TestCase):
    def test_late_motion_includes_11_minus_10_and_50_minus_49(self):
        data = torch.zeros(80, 72)
        data[40:79] = 1.0
        truth = data[30:].unsqueeze(0)
        result = grasp_study.evaluate(
            lambda x, ctx: 0.5 * truth, data, torch.tensor([0]), None
        )
        self.assertAlmostEqual(result["late_zero_change_mse"], 2 / 40)
        self.assertAlmostEqual(result["late_change_mse"], 0.5 / 40)
        self.assertAlmostEqual(result["late_rms_ratio"], 0.5)
        self.assertAlmostEqual(result["late_cosine"], 1.0)

    def test_freeze_rejects_changed_or_nonminimal_selection(self):
        mu, sd = torch.zeros(72), torch.ones(72)
        cfg = dict(roles_sha256="split")
        ck = dict(config=cfg, epoch=256, mean=mu, sd=sd)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(grasp_study, "ROOT", Path(tmp)),
            patch.object(grasp_study, "SEEDS", (42,)),
            patch.object(grasp_study, "verify", return_value=ck),
        ):
            out = Path(tmp) / "baseline_42"
            out.mkdir()
            write(out / "config.json", cfg)
            records = []
            for step, v in ((0, 1.0), (256, 0.5), (512, 0.5)):
                val = dict(raw_mse=v, mse=v, groups=[v] * 8)
                records.append(dict(step=step, score=v, val=val))
            (out / "curve.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in records)
            )
            info = dict(
                step=256, score=0.5, validation_mse=0.5, stopped=512, sha256="first"
            )
            write(out / "selection.json", info)
            grasp_study.freeze(["baseline"], cfg, mu, sd)
            write(out / "selection.json", dict(info, sha256="different"))
            with self.assertRaisesRegex(ValueError, "frozen"):
                grasp_study.freeze(["baseline"], cfg, mu, sd)
            ck["epoch"] = 512
            write(out / "selection.json", dict(info, step=512))
            with self.assertRaisesRegex(ValueError, "validation"):
                grasp_study.freeze(["baseline"], cfg, mu, sd)

    def test_export_order_and_persistence(self):
        raw = np.arange(80 * 72).reshape(80, 72)
        examples = [
            dict(
                id=f"{code}{i:02d}",
                start=0,
                taxel=i,
                trial="t",
                start_in_trial=0,
                condition=role,
            )
            for code, role in zip("AB", grasp_export.ROLES)
            for i in range(1, 13)
        ]
        pred = {
            e["id"]: {k: np.full((50, 3), v) for v, k in enumerate(grasp_export.ARMS)}
            for e in examples
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(grasp_export, "ROOT", Path(tmp)),
        ):
            grasp_export.export(examples, raw, pred, np.ones(72))
            with (Path(tmp) / "trajectories.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24 * 80 * 3)
            self.assertEqual(rows[29]["combined"], "")
            self.assertEqual(rows[30]["frame"], "1")
            self.assertEqual(float(rows[30]["combined"]), 3.0)
            self.assertEqual(float(rows[-1]["persistence"]), raw[29, 35])
            self.assertEqual(float(rows[-1]["actual"]), raw[-1, 35])


if __name__ == "__main__":
    unittest.main()
