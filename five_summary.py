"""Compare the selected 1M recipe against a single matched 5M architecture."""

import argparse
import json
from pathlib import Path

from grasp_summary import SEEDS, TESTS, read, write_csv
from million_summary import channel_metrics
from width_summary import FIT, TRANSFER, run_row, summary, table


def collect(root, prior, *, additional=()):
    references, records, means = {}, [], []
    split = read(prior / "frozen.json")["split"]
    expected = None
    for size, folder, width, recipe in (
        (1, prior, 264, "control"),
        (5, root, 576, "scale"),
        *additional,
    ):
        frozen = read(folder / "frozen.json")
        if frozen["selected_recipe"] != recipe or frozen["split"] != split:
            raise ValueError("Wrong comparison split or recipe")
        batch = []
        for seed in SEEDS:
            path = folder / f"{recipe}_{seed}"
            config = read(path / "config.json")
            frozen_run = frozen["runs"][path.name]
            if any(
                frozen_run[k] != v for k, v in read(path / "selection.json").items()
            ):
                raise ValueError("Checkpoint selection changed")
            if config["params"] != size * 1_000_000 or config["roles_sha256"] != split:
                raise ValueError("Parameter count or split changed")
            settings = {
                k: config[k]
                for k in (
                    "batch",
                    "epochs",
                    "lr",
                    "weight_decay",
                    "precision",
                    "loss",
                    "physics",
                    "level_jitter_sd",
                    "warmup_steps",
                    "decay",
                    "validation_every",
                    "selection",
                    "counts",
                    "source_manifest",
                    "validation_groups",
                )
            }
            settings.update(
                {k: config["recipe"][k] for k in ("gain_sd", "ema_decay", "peak_lr")}
            )
            settings["dropout"] = config["recipe"]["model"]["dropout"]
            if expected is None:
                expected = settings
            if settings != expected:
                raise ValueError("Unmatched training settings")
            row = run_row(folder, width, seed, references, folder=path)
            curve = {
                r["step"]: r
                for r in map(
                    json.loads, (path / "curve.jsonl").read_text().splitlines()
                )
            }
            row.update(channel_metrics(curve[row["selected_step"]]))
            row.update(
                {
                    "final_" + k: v
                    for k, v in channel_metrics(curve[row["final_step"]]).items()
                }
            )
            batch.append(row)
            records.append(dict(model=f"{size}M", **row))
        means.append(dict(model=f"{size}M", **summary(batch)))
    return records, means


def main(root, prior):
    records, means = collect(root, prior)
    write_csv(root / "metrics.csv", records)
    write_csv(root / "summary.csv", means)
    paired = []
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
        for a, b in zip(records[:3], records[3:], strict=True):
            if a["seed"] != b["seed"]:
                raise ValueError("Mismatched seeds")
            paired.append(
                dict(
                    metric=metric,
                    seed=a["seed"],
                    one=a[metric],
                    five=b[metric],
                    reduction_pct=100 * (1 - b[metric] / a[metric]),
                )
            )
    write_csv(root / "paired.csv", paired)
    write_tables(root, means, "1M and 5M")


def write_tables(root, means, title):
    display = [dict(r, width=r["model"]) for r in means]

    def render(fields, role=None):
        lines = table(display, fields, role)
        lines[0] = lines[0].replace("Width", "Model")
        return lines

    lines = [
        f"# {title} Channel Transformers",
        "",
        "Mean ± sample SD over the same three seeds. Lower error is better. "
        "[Per seed](metrics.csv) · [Full precision](summary.csv) · [Paired changes](paired.csv)",
        "",
        "## Training and validation",
        "",
        "The tables use all 318,303 training windows and 14,414 validation windows. "
        "Each selected checkpoint minimizes the combined validation score for that run. "
        "All final checkpoints are at step 7,464.",
        "",
        *render(FIT),
        "",
        "## Validation at the selected checkpoints",
        "",
        "The contribution of taxel 12 Y is its squared error divided by 72. The other "
        "column averages the remaining 71 channels. All 72 count toward selection.",
        "",
        *render(
            dict(
                raw_rmse="Raw RMSE",
                y12_contribution="Taxel 12 Y contribution",
                other_71_mse="Other 71 MSE",
            )
        ),
    ]
    for role, (name, n) in TESTS.items():
        lines.extend(["", f"## {name} · {n:,} windows", "", *render(TRANSFER, role)])
    lines.extend(
        [
            "",
            "Skill is the percentage reduction in MSE versus holding the last reading fixed. "
            "Change MSE, RMS ratio and cosine compare consecutive frame changes at leads 11–50.",
        ]
    )
    (root / "tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("five_results"))
    parser.add_argument("--prior", type=Path, default=Path("million_results"))
    args = parser.parse_args()
    main(args.root, args.prior)
