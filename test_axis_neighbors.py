"""Verify exact matching and that future readings do not select neighbors."""

import unittest
import numpy as np
from axis_neighbors import matches, pair_mse


class NeighborTests(unittest.TestCase):
    def test_distances(self):
        x = np.random.default_rng(42).normal(size=(8, 30, 72))
        direct = ((x[:, None] - x[None, :]) ** 2).mean((2, 3))
        np.testing.assert_allclose(pair_mse(x), direct, atol=1e-12)

    def test_selection(self):
        # Query 0 must skip its identical twin in validation. Training rows 2
        # and 3 share XY and cannot select each other for threshold calibration.
        rows = [
            dict(start=60 * i, n=60, x=x, y=0, split="val" if i < 2 else "train")
            for i, x in enumerate([0, 0, 1, 1, 2])
        ]
        data = np.zeros((5, 60, 72))
        data[2, 0] = 0.2
        data[3, 0] = 0.3
        data[4] += 1
        before = matches(rows, data.reshape(-1, 72))
        self.assertEqual(before["absolute_match"][0], 2)
        self.assertEqual(before["anchored_match"][0], 4)
        self.assertEqual(before["absolute_match"][2], 4)
        data[0, 30:] = 5
        after = matches(rows, data.reshape(-1, 72))
        for kind in ["absolute", "anchored"]:
            np.testing.assert_equal(before[kind + "_match"], after[kind + "_match"])
            self.assertAlmostEqual(after[kind + "_future"][0], 5)
            np.testing.assert_equal(
                before[kind + "_future"][2:], after[kind + "_future"][2:]
            )
