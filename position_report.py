"""Audit per-position performance using recorded per-grasp losses and window counts."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from long_report import read
from material import split
from run import check

BASE = Path("debug_results")


def groups(rows, report, h, experiment, label):
    table = defaultdict(list)
    p = report["persistence"]["trial_errors"]
    t = report["trained"]["trial_errors"]
    check(p.keys() == t.keys() == {r["id"] for r in rows}, "different trial sets")
    for r in rows:
        key = (r["object"], r["x"], r["y"])
        table[key].append((r["n"] - 29 - h, p[r["id"]], t[r["id"]]))
    aggregate = np.zeros(3)
    for (surface, x, y), values in sorted(table.items()):
        counts, baseline, model = np.asarray(values).T
        n = counts.sum()
        means = np.average([baseline, model], weights=counts, axis=1)
        aggregate += np.array([1, *means]) * n
        yield dict(
            experiment=experiment,
            horizon=h,
            condition=label,
            surface=surface,
            x=x,
            y=y,
            grasps=len(values),
            windows=int(n),
            grasp_wins=int((model < baseline).sum()),
            last_reading_mse=means[0],
            transformer_mse=means[1],
            reduction_pct=100 * (1 - means[1] / means[0]),
        )
    check(aggregate[0] == report["windows"], "window count")
    np.testing.assert_allclose(
        aggregate[1:] / aggregate[0],
        [report[k]["mse"] for k in ["persistence", "trained"]],
        rtol=1e-6,
    )


def main():
    rows = read(Path("results/manifest.json"))
    strict, _ = split(rows)
    table = []
    for h in [30, 50]:
        root = BASE / f"long{h}"
        width = read(root / "selection.json")["winner"]["width"]
        for s in ["A", "B"]:
            report = read(root / f"w{width}" / "refit" / (s + ".json"))
            table.extend(
                groups([r for r in rows if r["split"] == s], report, h, "original", s)
            )
        for s in ["wood", "paper", "tape_familiar", "tape_new", "metal"]:
            report = read(BASE / "material" / f"h{h}" / (s + ".json"))
            table.extend(
                groups([r for r in strict if r["split"] == s], report, h, "surfaces", s)
            )
    with (BASE / "material" / "by_position.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
