"""Plot the four frozen seed-42 forecasts for every preselected PR #6 example."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from transfer_plots import EXAMPLES, read_examples
from video_plots import (
    FRAMES,
    INK,
    LABELS,
    MUTED,
    OBJECTS,
    SHADE,
    key,
    read_csv,
    save,
    series,
    style,
)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

ROOT = Path("grasp_results")
ARMS = {
    "baseline": "Baseline",
    "context": "Context only",
    "loss": "Multi-scale loss only",
    "combined": "Context + loss",
}
GALLERIES = {
    "positions": "A · Unseen positions on familiar objects",
    "tape": "B · Unseen duct tape at familiar poses",
}


def read_predictions(path, examples):
    """Validate all XYZ rows before rendering. Join forecasts at observation 0."""
    groups = defaultdict(list)
    for row in read_csv(path):
        groups[row["id"], row["axis"]].append(row)
    if set(groups) != {(name, axis) for name in examples for axis in "XYZ"}:
        raise ValueError("Expected all 24 examples with exactly X, Y and Z")
    traces = {}
    for group, records in groups.items():
        rows = sorted(records, key=lambda r: int(r["frame"]))
        np.testing.assert_array_equal(series(rows, "frame"), FRAMES)
        actual = series(rows, "actual")
        data = {"history": actual[:30], "actual": actual[29:]}
        for arm in (*ARMS, "persistence"):
            if any(r[arm] != "" for r in rows[:30]):
                raise ValueError(f"Forecast during observation in {group}, {arm}")
            data[arm] = np.r_[actual[29], series(rows[30:], arm)]
        np.testing.assert_allclose(data["persistence"], actual[29], atol=0.01, rtol=0)
        traces[group] = data
    return traces


def draw(path, ex, traces):
    """Compare forecasts on identical row limits, including every measured point."""
    fig, axes = plt.subplots(3, 4, figsize=(17, 10.5), sharex=True, sharey="row")
    fig.subplots_adjust(
        left=0.093, right=0.975, top=0.715, bottom=0.10, wspace=0.135, hspace=0.34
    )
    name = ex["id"]
    role = "Unseen position" if ex["condition"] == "positions" else "Unseen material"
    fig.text(
        0.033,
        0.935,
        f"{name}   /   {role}   ·   {OBJECTS[ex['object']]}   ·   Taxel {ex['taxel']}",
        color=INK,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.975,
        0.94,
        "30 observed   /   50 future   /   Seed 42",
        color=MUTED,
        fontsize=12,
        ha="right",
    )
    trial = " / ".join(ex["trial"].split("/")[-2:])
    fig.text(
        0.033,
        0.888,
        f"XY ({ex['x']}, {ex['y']})   ·   {ex['angle']}°   ·   {trial}   ·   "
        f"Window start {ex['start_in_trial']}   ·   {ex['group'].capitalize()} observed "
        f"change (percentile {ex['history_percentile']:.1f})",
        color=MUTED,
        fontsize=12,
    )
    labels = {**LABELS, "video": "Model forecast"}
    fig.legend(
        handles=[
            Line2D([], [], label=labels[k], lw=2.1, **key(k), markevery=[1])
            for k in ("history", "actual", "video", "persistence")
        ],
        loc="center left",
        bbox_to_anchor=(0.033, 0.844),
        borderaxespad=0,
        ncol=4,
        labelcolor=INK,
        frameon=False,
        fontsize=12,
        columnspacing=2,
    )
    fig.text(
        0.975,
        0.844,
        "RMSE over frames 1–50   ·   Lower is better",
        ha="right",
        va="center",
        color=MUTED,
        fontsize=11.5,
    )
    for row, axis in zip(axes, "XYZ"):
        data = traces[name, axis]
        vals = np.concatenate(list(data.values()))
        span = np.ptp(vals)
        pad = max(0.10 * span, 0.5)
        row[0].set_ylim(vals.min() - pad, vals.max() + pad)
        row[0].yaxis.set_major_locator(MaxNLocator(4))
        row[0].yaxis.set_major_formatter(
            StrMethodFormatter("{x:,.0f}" if span >= 4 else "{x:,.1f}")
        )
        row[0].set_ylabel(
            axis, color=INK, fontsize=17, rotation=0, va="center", weight="bold"
        )
        row[0].yaxis.set_label_coords(-0.30, 0.5)
        for ax, (arm, label) in zip(row, ARMS.items()):
            style(ax)
            if axis == "X":
                ax.text(
                    0.5,
                    1.30,
                    label,
                    transform=ax.transAxes,
                    ha="center",
                    color=INK,
                    fontsize=14,
                    weight="bold",
                )
            rmse = np.sqrt(np.mean((data[arm][1:] - data["actual"][1:]) ** 2))
            ax.set_title(f"RMSE {rmse:,.1f}", color=MUTED, fontsize=11.5, pad=7)
            ax.axvspan(0, 50, color=SHADE, zorder=-3)
            ax.axvline(0, color=MUTED, lw=1.1, ls=(0, (2, 2)), zorder=1)
            for k in ("history", "persistence", arm, "actual"):
                ax.plot(
                    FRAMES[:30] if k == "history" else FRAMES[29:],
                    data[k],
                    **key("video" if k == arm else k),
                    lw=1.45 if k in (arm, "persistence") else 1.6,
                    markevery=(5, 5),
                )
    axes[0, 0].set_xticks([-29, -15, 0, 10, 20, 30, 40, 50])
    axes[0, 0].set_xlim(-29, 50)
    fig.text(
        0.53,
        0.028,
        "Frames from last observation   ·   Shading marks the forecast interval"
        "   ·   Sensor counts on a shared scale within each row",
        ha="center",
        color=MUTED,
        fontsize=11.5,
    )
    save(fig, path)


def gallery(folder, condition, examples, traces):
    folder.mkdir(exist_ok=True)
    lines = [
        f"# {GALLERIES[condition]} · 30→50",
        "[Study](../../GRASP.md) · [Low change](#low-change) · "
        "[Typical change](#typical-change) · [High change](#high-change) · "
        "[Trajectory CSV](../trajectories.csv)",
        "Each column shows a seed 42 forecast for the same trial, zero-based window "
        "start and taxel. The baseline uses tactile history alone. Context adds object "
        "properties and the initial grasp pose. The multi-scale loss penalizes errors "
        "in predicted changes over 1, 5 and 10 frames. The final column uses both.",
        "The vertical line marks the last of 30 observations. Each row shares a scale "
        "in raw sensor counts. The gray dashed line repeats the last reading. "
        "Panel RMSE measures error over the next 50 frames for the displayed axis. "
        "The [original examples](../../video_results/examples.json) were selected "
        "by observed motion before scoring.",
    ]
    for group in ("low", "typical", "high"):
        lines.append(f"## {group.capitalize()} change")
        for name, ex in sorted(examples.items()):
            if ex["condition"] != condition or ex["group"] != group:
                continue
            draw(folder / f"{name}.png", ex, traces)
            title = (
                f"{name} · {OBJECTS[ex['object']]} · XY ({ex['x']}, {ex['y']})"
                f" · {ex['angle']}° · Taxel {ex['taxel']}"
            )
            lines.extend(
                [f"**{title}**", f"![{title} · All four forecasts]({name}.png)"]
            )
    (folder / "README.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def main(root=ROOT):
    root = Path(root)
    examples = read_examples(EXAMPLES)
    traces = read_predictions(root / "trajectories.csv", examples)
    for condition in GALLERIES:
        gallery(root / condition, condition, examples, traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="Directory containing trajectories.csv"
    )
    main(parser.parse_args().root)
