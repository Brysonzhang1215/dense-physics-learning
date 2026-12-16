"""Summarize the four matched PR #6 experiments without loading a model."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import warnings

TESTS = {
    "positions": ("A · Unseen positions on familiar objects", 44246),
    "tape": ("B · Unseen duct tape at familiar poses", 50827),
}
ARMS = {
    "baseline": "Baseline",
    "context": "Context only",
    "loss": "Multi-scale loss only",
    "combined": "Combined",
}
SEEDS = (42, 43, 44)
METRICS = {
    "mse": "MSE",
    "mse50": "Frame 50 MSE",
    "skill_pct": "Skill (%)",
    "late_change_mse": "Change MSE",
    "late_cosine": "Cosine",
    "late_rms_ratio": "RMS ratio",
}
REFERENCES = ("persistence_mse", "late_zero_change_mse")


def read(path):
    return json.loads(path.read_text())


def write_csv(path, records):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def scores(root, role, arm, seed, frozen):
    folder = root / f"{arm}_{seed}"
    selected = read(folder / "selection.json")
    if selected["seed"] != seed or (
        frozen is not None and selected != frozen["runs"][folder.name]
    ):
        raise ValueError(f"Unmatched selection in {folder}")
    path = folder / f"{role}.json"
    result = read(path)
    if result["windows"] != TESTS[role][1]:
        raise ValueError(f"Unexpected window count in {path}")
    for key in (*REFERENCES, "mse", "mse50", "late_change_mse"):
        if not math.isfinite(result[key]) or result[key] < 0:
            raise ValueError(f"Invalid {key} in {path}")
    for key in ("late_cosine", "late_rms_ratio"):
        if result[key] is not None and not math.isfinite(result[key]):
            raise ValueError(f"Invalid {key} in {path}")
    base = result["persistence_mse"]
    result["skill_pct"] = 100 * (1 - result["mse"] / base) if base else None
    return dict(
        condition=role,
        arm=arm,
        seed=seed,
        windows=result["windows"],
        selected_step=selected["step"],
        validation_score=selected["score"],
        validation_mse=selected["validation_mse"],
        **{k: result[k] for k in (*METRICS, *REFERENCES)},
    )


def summarize(rows, notes):
    first = rows[0]
    summary = {k: first[k] for k in ("condition", "arm", "windows")}
    summary["seeds"] = len(rows)
    for key in METRICS:
        values = [row[key] for row in rows]
        missing = [str(r["seed"]) for r in rows if r[key] is None]
        if missing:
            note = (
                f"{first['condition']} · {first['arm']} · {METRICS[key]} "
                f"undefined for seed(s) {', '.join(missing)}."
            )
            warnings.warn(note, stacklevel=2)
            notes.append(note)
        summary[key + "_mean"] = None if missing else mean(values)
        summary[key + "_sd"] = None if missing else stdev(values)
    return summary


def cell(row, key):
    avg, sd = row[key + "_mean"], row[key + "_sd"]
    if avg is None:
        return "—"

    def number(x):
        if 0 < abs(x) < 0.0001:
            return f"{x:.3e}"
        if key == "skill_pct":
            return f"{x:.2f}"
        return f"{x:.5g}"

    return f"{number(avg)} ± {number(sd)}"


def main(root):
    path = root / "frozen.json"
    frozen = read(path) if path.exists() else None
    records, results, notes = [], [], []
    lines = [
        "# 30→50 forecasts by test",
        "",
        "Mean ± sample SD across seeds 42, 43 and 44. Errors use channels "
        "standardized with training statistics. Skill is the percentage reduction "
        "in MSE against repeating the last observation.",
        "",
        "Change MSE, cosine and RMS ratio compare consecutive changes at frames "
        "11–50. Lower change MSE and higher cosine are better. An RMS ratio of 1 "
        "means predicted and observed changes have the same RMS amplitude.",
        "",
        "[Individual seeds](metrics.csv) · [Full precision](summary.csv)",
    ]
    for role, (title, count) in TESTS.items():
        lines.extend(
            [
                "",
                f"## {title} · {count:,} windows",
                "",
                "| Arm | " + " | ".join(METRICS.values()) + " |",
                "|---|" + "---:|" * len(METRICS),
            ]
        )
        reference = None
        for arm, name in ARMS.items():
            rows = [scores(root, role, arm, seed, frozen) for seed in SEEDS]
            if reference is None:
                reference = rows[0]
            for row in rows:
                for key in REFERENCES:
                    if not math.isclose(row[key], reference[key], rel_tol=1e-9):
                        raise ValueError(
                            f"Unmatched {key} for {role}/{arm}/{row['seed']}"
                        )
            records.extend(rows)
            summary = summarize(rows, notes)
            results.append(summary)
            cells = [name] + [cell(summary, key) for key in METRICS]
            lines.append("| " + " | ".join(cells) + " |")
    if notes:
        lines.extend(["", "A dash marks an incomplete three-seed statistic.", ""])
        lines.extend(f"- {note}" for note in notes)
    write_csv(root / "metrics.csv", records)
    write_csv(root / "summary.csv", results)
    (root / "tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("grasp_results"))
    main(parser.parse_args().root)
