"""Aggregate the 1M, 5M and 20M runs and compare paired training seeds."""

import argparse
from pathlib import Path

from five_summary import collect, write_tables
from grasp_summary import SEEDS, write_csv


def main(root, one, five):
    records, means = collect(five, one, additional=((20, root, 1152, "scale"),))
    paired = []
    by_seed = {(r["seed"], r["model"]): r for r in records}
    for metric in (
        "train_mse",
        "final_train_mse",
        "validation_mse",
        "final_validation_mse",
        "positions_mse",
        "positions_mse50",
        "tape_mse",
        "tape_mse50",
    ):
        for seed in SEEDS:
            errors = [by_seed[seed, name][metric] for name in ("1M", "5M", "20M")]
            a, b, c = errors
            paired.append(
                dict(
                    metric=metric,
                    seed=seed,
                    one=a,
                    five=b,
                    twenty=c,
                    reduction_vs_1m_pct=100 * (1 - c / a),
                    reduction_vs_5m_pct=100 * (1 - c / b),
                )
            )
    write_csv(root / "paired.csv", paired)
    write_csv(root / "metrics.csv", records)
    write_csv(root / "summary.csv", means)
    write_tables(root, means, "1M, 5M and 20M")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("twenty_results"))
    parser.add_argument("--one", type=Path, default=Path("million_results"))
    parser.add_argument("--five", type=Path, default=Path("five_results"))
    args = parser.parse_args()
    main(args.root, args.one, args.five)
