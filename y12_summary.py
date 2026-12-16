"""Compare 20M forecasts on the same 71 channels with and without sensor 12 Y."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from grasp_summary import REFERENCES, SEEDS, TESTS, cell, read, write_csv
from width_summary import TRANSFER, checked_scores, summary

MODELS = {"original": "Original 20M", "removed": "Without 12Y"}
FIT = {
    "train_mse": "Train MSE",
    "train_mse50": "Train at 50",
    "validation_mse": "Validation MSE",
    "validation_mse50": "Validation at 50",
    "raw_rmse": "Validation RMSE in counts",
}


def selected(folder, frozen, seed, removed):
    cfg = read(folder / "config.json")
    choice = read(folder / "selection.json")
    pin = frozen["runs"][folder.name]
    curve = [json.loads(s) for s in (folder / "curve.jsonl").read_text().splitlines()]
    best = min(curve, key=lambda r: r["score"])
    if (
        frozen["selected_recipe"] != "scale"
        or cfg["roles_sha256"] != frozen["split"]
        or cfg["recipe"]["model"].get("remove_y12", False) != removed
        or (cfg["seed"], choice["seed"]) != (seed, seed)
        or (cfg["params"], cfg["width"], cfg["i"], cfg["h"])
        != (20_000_000, 1152, 30, 50)
        or cfg["counts"]["val"]["windows"] != 14414
        or any(pin[k] != v for k, v in choice.items())
        or best["step"] != choice["step"]
        or best["score"] != choice["score"]
        or best["val"]["mse"] != choice["validation_mse"]
        or choice["stopped"] != 7464
        or curve[-1]["step"] != 7464
    ):
        raise ValueError(f"Unexpected run or checkpoint in {folder}")
    return best


def replay(folder, best, original):
    """Check each re-scored channel against the selected checkpoint's own log."""
    val = read(folder / "val.json")
    expected = best["val"]["channels"]
    if original:
        expected = expected[:34] + expected[35:]
    if (
        len(expected) != 71
        or len(val["channels"]) != 71
        or len(val["leads"]) != 50
        or len(val["groups"]) != 8
        or any(
            not math.isfinite(x) or x < 0
            for x in [val["raw_mse"], *val["channels"], *val["leads"], *val["groups"]]
        )
        or not math.isclose(mean(val["channels"]), val["mse"], rel_tol=1e-9)
        or not math.isclose(mean(val["leads"]), val["mse"], rel_tol=1e-9)
        or any(
            not math.isclose(a, b, rel_tol=2e-4, abs_tol=1e-9)
            for a, b in zip(val["channels"], expected, strict=True)
        )
    ):
        raise ValueError(f"Invalid 71-channel replay in {folder}")
    return val


def collect(root, prior):
    records, means, leads, references = [], [], [], {}
    old, new = (read(path / "frozen.json") for path in (prior, root))
    if old["split"] != new["split"]:
        raise ValueError("Different training and test splits")
    for model, source, frozen in (("original", prior, old), ("removed", root, new)):
        original = model == "original"
        batch = []
        for seed in SEEDS:
            best = selected(source / f"scale_{seed}", frozen, seed, not original)
            folder = root / (f"original_{seed}" if original else f"scale_{seed}")
            val = replay(folder, best, original)
            run = dict(seed=seed, selected_step=best["step"])
            for lead, mse in enumerate(val["leads"], 1):
                leads.append(dict(model=model, **run, lead=lead, validation_mse=mse))
            row = dict(
                width=1152,
                params=20_000_000,
                **run,
                validation_mse=val["mse"],
                validation_mse50=val["leads"][-1],
                raw_rmse=math.sqrt(val["raw_mse"]),
            )
            for role in ("train", *TESTS):
                scores = checked_scores(folder, role, references)
                for key in ("windows", *TRANSFER, *REFERENCES):
                    row[f"{role}_{key}"] = scores[key]
            batch.append(row)
            records.append(dict(model=model, **row))
        means.append(dict(model=model, **summary(batch)))
    return records, means, leads


def paired(records):
    runs = {(r["model"], r["seed"]): r for r in records}
    fields = list(FIT) + [f"{role}_{key}" for role in TESTS for key in ("mse", "mse50")]
    for metric in fields:
        for seed in SEEDS:
            a, b = (runs[model, seed][metric] for model in MODELS)
            yield dict(
                metric=metric,
                seed=seed,
                original=a,
                removed=b,
                reduction_pct=100 * (1 - b / a) if a else None,
            )


def channel_scores(root):
    """Compare per-sensor errors on the same validation outputs across seeds."""
    data = {
        k: [read(root / f"{k}_{seed}" / "val.json")["channels"] for seed in SEEDS]
        for k in ("original", "scale")
    }
    for index, channel in enumerate(c for c in range(72) if c != 34):
        old, new = ([row[index] for row in data[key]] for key in ("original", "scale"))
        a, b = mean(old), mean(new)
        yield dict(
            sensor=1 + channel // 3,
            axis="XYZ"[channel % 3],
            original_mse=a,
            removed_mse=b,
            reduction_pct=100 * (1 - b / a) if a else None,
            seeds_improved=sum(y < x for x, y in zip(old, new, strict=True)),
        )


def table(means, fields, prefix=""):
    lines = [
        "| Model | " + " | ".join(fields.values()) + " |",
        "|---|" + "---:|" * len(fields),
    ]
    for row in means:
        values = [MODELS[row["model"]], *(cell(row, prefix + k) for k in fields)]
        lines.append("| " + " | ".join(values) + " |")
    return lines


def main(root, prior):
    records, means, leads = collect(root, prior)
    write_csv(root / "metrics.csv", records)
    write_csv(root / "summary.csv", means)
    write_csv(root / "paired.csv", list(paired(records)))
    write_csv(root / "validation_by_lead.csv", leads)
    write_csv(root / "validation_by_channel.csv", list(channel_scores(root)))
    lines = [
        "# 20M Transformer · 30 observed frames and 50 forecasts",
        "",
        "Both models are scored on the same 71 outputs. The original used all 72 "
        "channels for training, checkpoint selection and input. The retrained model "
        "excluded sensor 12 Y throughout. Both retain sensor 12 X and Z.",
        "",
        "Each cell shows the mean ± sample SD over seeds 42, 43 and 44 at the "
        "validation-selected checkpoints. MSE uses training-set standard deviations. "
        "Frame 50 is the last forecast.",
        "",
        "[Individual runs](metrics.csv) · [Full precision](summary.csv) · "
        "[Paired reductions](paired.csv) · [Validation by frame](validation_by_lead.csv) · "
        "[Validation by sensor and axis](validation_by_channel.csv)",
        "",
        "A positive paired reduction means the retrained model reduced the error "
        "relative to the original model with the same seed.",
        "",
        "## Training and validation",
        "",
        "Scores cover 318,303 training windows and 14,414 validation windows.",
        "",
        *table(means, FIT),
    ]
    for role, (title, count) in TESTS.items():
        lines.extend(
            [
                "",
                f"## {title} · {count:,} windows",
                "",
                *table(means, TRANSFER, role + "_"),
            ]
        )
    lines.extend(
        [
            "",
            "Skill measures the percentage reduction in MSE against holding the last reading fixed. "
            "Change MSE, RMS ratio and cosine compare consecutive changes at frames 11–50. "
            "An RMS ratio of 1 means matching amplitude. Higher cosine means closer directional agreement.",
        ]
    )
    (root / "tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("y12_results"))
    parser.add_argument("--prior", type=Path, default=Path("twenty_results"))
    args = parser.parse_args()
    main(args.root, args.prior)
