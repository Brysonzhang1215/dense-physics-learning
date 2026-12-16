"""Aggregate the fixed 1M and prior width runs without touching model weights."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from grasp_summary import SEEDS, TESTS, read, write_csv
from width_summary import FIT, TRANSFER, run_row, summary, table


def channel_metrics(check):
    # Taxel 12 Y was identified in the earlier regularization study.
    # Keep all channels in the selection rule and both transfer tests.
    val = check["val"]
    channels = val["channels"]
    if len(channels) != 72:
        raise ValueError("Missing validation channel")
    np.testing.assert_allclose(mean(channels), val["mse"], rtol=1e-7)
    return dict(
        raw_rmse=val["raw_mse"] ** 0.5,
        y12_contribution=channels[34] / 72,
        other_71_mse=mean(channels[:34] + channels[35:]),
    )


def compare(root, records, choice):
    """Compute paired differences by seed before reporting their direction."""
    with Path("video_results/metrics.csv").open(newline="") as f:
        baseline = [r for r in csv.DictReader(f) if r["model"] == "t13"]
    paired = []
    for role, (_, count) in TESTS.items():
        for seed in SEEDS:
            (old,) = (
                r for r in baseline if r["condition"] == role and int(r["seed"]) == seed
            )
            if int(old["windows"]) != count:
                raise ValueError("T1 + T3 split mismatch")
            models = {r["model"]: r for r in records if r["seed"] == seed}
            for key in ("mse", "mse50"):
                metric = f"{role}_{key}"
                new = models[choice][metric]
                scores = {
                    "T1 + T3": float(old[key]),
                    **{k: r[metric] for k, r in models.items() if k != choice},
                }
                for reference, score in scores.items():
                    paired.append(
                        dict(
                            split=role,
                            metric=key,
                            seed=seed,
                            selected=choice,
                            reference=reference,
                            selected_error=new,
                            reference_error=score,
                            reduction_pct=100 * (1 - new / score),
                        )
                    )
    write_csv(root / "paired.csv", paired)


def main(root, prior):
    frozen = read(root / "frozen.json")
    old = read(prior / "frozen.json")
    if old["split"] != frozen["split"]:
        raise ValueError("Incompatible splits")
    recipes = frozen["recipes"]
    scores = frozen["validation_scores"]
    choice = frozen["selected_recipe"]
    if choice != min(recipes, key=scores.get):
        raise ValueError("Incorrect recipe choice")
    records, grouped, references = [], [], {}
    for name, width in [
        ("w48", 48),
        ("w96", 96),
        ("w192", 192),
        *[(r, 264) for r in recipes],
    ]:
        current = name in recipes
        parent, manifest = (root, frozen) if current else (prior, old)
        batch = []
        for seed in SEEDS:
            folder = parent / f"{name}_{seed}"
            row = run_row(parent, width, seed, references, folder=folder)
            if current and row["params"] != 1_000_000:
                raise ValueError("Wrong parameter count")
            choice_record = read(folder / "selection.json")
            pin = manifest["runs"][folder.name]
            if any(pin[k] != v for k, v in choice_record.items()):
                raise ValueError("Frozen checkpoint changed")
            curve = {
                p["step"]: p
                for p in map(
                    json.loads, (folder / "curve.jsonl").read_text().splitlines()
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
            records.append(dict(model=name, **row))
        aggregate = summary(batch)
        if current:
            np.testing.assert_allclose(
                scores[name], aggregate["selection_score_mean"], rtol=1e-10
            )
        grouped.append(dict(model=name, **aggregate))
    write_csv(root / "metrics.csv", records)
    write_csv(root / "summary.csv", grouped)
    compare(root, records, choice)
    display = [dict(row, width=row["model"]) for row in grouped]

    def render(labels, role=None):
        parts = table(display, labels, role)
        parts[0] = parts[0].replace("Width", "Model")
        return parts

    lines = [
        "# 30→50 Transformer results",
        "",
        f"Validation selected **{choice}** among the million-parameter models. "
        "The w48, w96 and w192 rows reproduce the [prior width study](../WIDTH.md). "
        "Each value is the mean ± sample SD over seeds 42, 43 and 44.",
        "",
        "[Per seed](metrics.csv) · [Full precision](summary.csv) · "
        "[Matched comparisons including T1 + T3](paired.csv)",
        "",
        "## Training and validation",
        "",
        "Full training MSE covers 318,303 windows. Validation covers 14,414. "
        "Selected checkpoints minimize the combined validation score for each seed. "
        "Final checkpoints are always at step 7,464.",
        "",
        *render(FIT),
        "",
        "## Validation diagnostics at selection",
        "",
        "Raw RMSE is in sensor counts. The Y channel of taxel 12 was identified "
        "in the [earlier study](../REGULARIZATION.md). Its MSE divided by 72 is "
        "its contribution to total standardized MSE. The remaining-channel MSE "
        "averages the other 71 channels. All 72 count for model selection.",
        "",
        *render(
            dict(
                raw_rmse="Raw RMSE",
                y12_contribution="Taxel 12 Y contribution",
                other_71_mse="Other 71 MSE",
            )
        ),
    ]
    for role, (name, windows) in TESTS.items():
        lines.extend(
            ["", f"## {name} · {windows:,} windows", "", *render(TRANSFER, role)]
        )
    lines.extend(
        [
            "",
            "Skill is the percentage reduction in MSE from repeating the last frame. "
            "Change MSE, RMS ratio and cosine measure predicted versus observed frame-to-frame movement for leads 11–50.",
        ]
    )
    (root / "tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("million_results"))
    parser.add_argument("--prior", type=Path, default=Path("width_results"))
    args = parser.parse_args()
    main(args.root, args.prior)
