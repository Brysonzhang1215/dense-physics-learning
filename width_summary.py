"""Summarize nine context-only 30→50 fits from saved scores, without loading models."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from grasp_summary import REFERENCES, SEEDS, TESTS, cell, read, write_csv

WIDTHS = (48, 96, 192)
TRAIN_COUNT = 318303
FIT = {
    "train_mse": "Train MSE · selected",
    "final_train_mse": "Train MSE · final",
    "validation_mse": "Validation MSE · selected",
    "final_validation_mse": "Validation MSE · final",
    "selection_score": "Score · selected",
    "final_score": "Score · final",
}
TRANSFER = {
    "mse": "MSE",
    "mse50": "Frame 50 MSE",
    "skill_pct": "Skill (%)",
    "late_change_mse": "Change MSE",
    "late_rms_ratio": "RMS ratio",
    "late_cosine": "Cosine",
}


def checked_scores(folder, name, references):
    role = "train" if name == "final_train" else name
    path = folder / f"{name}.json"
    scores = read(path)
    count = TRAIN_COUNT if role == "train" else TESTS[role][1]
    if scores["windows"] != count:
        raise ValueError(f"Unexpected window count in {path}")
    ref = references.setdefault(role, scores)
    for key in REFERENCES:
        if not math.isclose(scores[key], ref[key], rel_tol=1e-9):
            raise ValueError(f"Unmatched {key} in {path}")
    for key in ("mse", "mse50", "late_change_mse", *REFERENCES):
        if not math.isfinite(scores[key]) or scores[key] < 0:
            raise ValueError(f"Invalid {key} in {path}")
    for key in ("late_cosine", "late_rms_ratio"):
        value = scores[key]
        if value is not None and not math.isfinite(value):
            raise ValueError(f"Invalid {key} in {path}")
    base = scores["persistence_mse"]
    scores["skill_pct"] = 100 * (1 - scores["mse"] / base) if base else None
    return scores


def run_row(root, width, seed, references, *, folder=None):
    if folder is None:
        folder = root / f"w{width}_{seed}"
    config = read(folder / "config.json")
    choice = read(folder / "selection.json")
    if config["width"] != width or config["seed"] != seed or choice["seed"] != seed:
        raise ValueError(f"Width or seed mismatch in {folder}")
    if (config["i"], config["h"]) != (30, 50) or config["counts"]["val"][
        "windows"
    ] != 14414:
        raise ValueError(f"Unexpected forecast length or validation split in {folder}")
    curve = [json.loads(s) for s in (folder / "curve.jsonl").read_text().splitlines()]
    if (
        not curve
        or curve[0]["step"] != 0
        or any(a["step"] >= b["step"] for a, b in zip(curve, curve[1:]))
    ):
        raise ValueError(f"Invalid learning curve in {folder}")
    best = min(curve, key=lambda r: r["score"])
    last = curve[-1]
    if (
        best["step"] != choice["step"]
        or best["score"] != choice["score"]
        or best["val"]["mse"] != choice["validation_mse"]
        or last["step"] != choice["stopped"]
    ):
        raise ValueError(f"Validation selection mismatch in {folder}")
    train = checked_scores(folder, "train", references)
    final = checked_scores(folder, "final_train", references)
    row = dict(
        width=width,
        params=config["params"],
        seed=seed,
        selected_step=best["step"],
        final_step=last["step"],
        train_mse=train["mse"],
        final_train_mse=final["mse"],
        validation_mse=best["val"]["mse"],
        final_validation_mse=last["val"]["mse"],
        selection_score=best["score"],
        final_score=last["score"],
    )
    if any(not math.isfinite(row[k]) or row[k] < 0 for k in FIT):
        raise ValueError(f"Invalid training or validation metric in {folder}")
    for role in TESTS:
        result = checked_scores(folder, role, references)
        for key in ("windows", *TRANSFER, *REFERENCES):
            row[f"{role}_{key}"] = result[key]
    return row


def summary(rows):
    if len({r["params"] for r in rows}) != 1:
        raise ValueError("Parameter count changed between seeds of the same width")
    first = rows[0]
    record = dict(width=first["width"], params=first["params"], seeds=len(rows))
    for key in first:
        if key in ("width", "params", "seed"):
            continue
        if key.endswith("_windows"):
            record[key] = first[key]
            continue
        values = [r[key] for r in rows]
        valid = None not in values
        record[key + "_mean"] = mean(values) if valid else None
        record[key + "_sd"] = stdev(values) if valid else None
    return record


def table(rows, labels, role=None):
    fields = ["Width", "Parameters", *labels.values()]
    lines = ["| " + " | ".join(fields) + " |", "|" + "---:|" * len(fields)]
    for row in rows:
        # Use the same display precision as the PR #6 score tables.
        prefix = role + "_" if role else ""
        values = {k[len(prefix) :]: v for k, v in row.items() if k.startswith(prefix)}
        cells = [str(row["width"]), f"{row['params']:,}"] + [
            cell(values, k) for k in labels
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def main(root):
    expected = {f"w{w}_{s}" for w in WIDTHS for s in SEEDS}
    actual = {p.name for p in root.glob("w[0-9]*_*") if p.is_dir()}
    if actual != expected:
        raise ValueError(
            f"Expected nine matched runs. Check {sorted(actual ^ expected)}"
        )
    references, records, summaries = {}, [], []
    for width in WIDTHS:
        rows = [run_row(root, width, seed, references) for seed in SEEDS]
        records.extend(rows)
        summaries.append(summary(rows))

    lines = [
        "# 30→50 context-only Transformer by width",
        "",
        "Mean ± sample SD across seeds 42, 43 and 44. MSE uses channels standardized "
        "with training statistics. [Individual runs](metrics.csv) · [Full precision](summary.csv)",
        "",
        "## Fit at selection and at the final update",
        "",
        "Training MSE covers all 318,303 windows. Validation MSE covers all 14,414 windows. "
        "The selected checkpoint minimizes a validation score that gives equal weight "
        "to standardized, raw and per-position MSE relative to persistence. Lower is better.",
        "",
        *table(summaries, FIT),
        "",
        "## Transfer at the selected checkpoint",
        "",
        "Skill measures the percentage reduction in MSE against repeating the last reading. "
        "Change MSE, RMS ratio and cosine compare successive changes at frames 11–50. "
        "An RMS ratio of 1 indicates matching movement amplitude. Higher cosine means "
        "better alignment of simultaneous changes.",
    ]
    for role, (title, count) in TESTS.items():
        lines.extend(
            [
                "",
                f"### {title} · {count:,} windows",
                "",
                *table(summaries, TRANSFER, role),
            ]
        )
    if any(None in r.values() for r in summaries):
        lines.extend(
            ["", "A dash means the metric was undefined for at least one seed."]
        )
    write_csv(root / "metrics.csv", records)
    write_csv(root / "summary.csv", summaries)
    (root / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("width_results"))
    main(parser.parse_args().root)
