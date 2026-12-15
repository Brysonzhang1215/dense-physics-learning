"""Check that trajectory choices are reproducible from the recorded past."""

from collections import Counter
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from material_axis import CONTEXT, H, FIVE, partition, preflight
from video_examples import (
    CONDITIONS,
    EXAMPLES,
    TARGETS,
    motion,
    previous_ids,
    select,
    verify,
)


class HistoryTests(unittest.TestCase):
    def test_observed_xyz_only(self):
        # Noise and drift in different axes of one taxel together outrank the
        # largest individual channel. The second window also checks a tie.
        data = torch.zeros(160, 72)
        data[:30, 0] = torch.arange(30) * 4
        data[:30, 6:9] = torch.arange(30)[:, None] * 3
        data[80:110, 1] = data[80:110, 71] = torch.arange(30)
        rms, taxels = motion(data, [0, 80])
        np.testing.assert_array_equal(taxels, [3, 1])
        np.testing.assert_allclose(rms, np.sqrt(np.array([43, 2]) / 72))
        data[30:80] = data[110:] = float("nan")
        after = motion(data, [0, 80])
        np.testing.assert_array_equal(rms, after[0])
        np.testing.assert_array_equal(taxels, after[1])

    def test_frozen_roles_and_diversity(self):
        rows, _ = partition(json.loads(Path("results/manifest.json").read_text()))
        trials = {r["id"]: r for r in rows}
        frozen = json.loads(EXAMPLES.read_text())
        previous = previous_ids()
        self.assertEqual(len(frozen), 24)
        for c, label in CONDITIONS.items():
            entries = [r for r in frozen if r["condition"] == c]
            self.assertEqual(
                [r["id"] for r in entries], [f"{label}{i:02d}" for i in range(1, 13)]
            )
            self.assertEqual(
                Counter(r["group"] for r in entries), dict.fromkeys(TARGETS, 4)
            )
            self.assertEqual(len({r["trial"] for r in entries}), 12)
            self.assertEqual(len({(r["x"], r["y"]) for r in entries}), 12)
            self.assertEqual(len({r["taxel"] for r in entries}), 11)
            self.assertEqual(
                {r["object"] for r in entries},
                FIVE if c == "positions" else {"woodBarTape"},
            )
            self.assertEqual(sum(r["previous"] for r in entries), 2)
            for r in entries:
                trial = trials[r["trial"]]
                self.assertEqual(trial["split"], c)
                for k in ("x", "y", "angle", "object"):
                    self.assertEqual(r[k], trial[k])
                self.assertLessEqual(
                    abs(r["history_percentile"] - TARGETS[r["group"]]), 5
                )
                self.assertTrue(1 <= r["taxel"] <= 24)
                self.assertEqual(r["start"], trial["start"] + r["start_in_trial"])
                self.assertTrue(0 <= r["start_in_trial"] <= trial["n"] - CONTEXT - H)
                if r["previous"]:
                    self.assertEqual(
                        previous[c, r["group"]],
                        (trial["id"], r["start_in_trial"], r["taxel"]),
                    )

    @unittest.skipUnless(Path("data/raw.npy").is_file(), "requires audited raw data")
    def test_rebuild_and_detect_edited_identity(self):
        rows, _, data, *_ = preflight()
        examples = select(rows, data, previous_ids())
        frozen = json.loads(EXAMPLES.read_text())
        verify(frozen, examples)
        frozen[5]["start"] += 1
        with self.assertRaisesRegex(ValueError, "start"):
            verify(frozen, examples)


if __name__ == "__main__":
    unittest.main()
