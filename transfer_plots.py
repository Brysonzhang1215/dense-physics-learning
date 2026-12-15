"""Render the seed-42 transfer forecasts on the 24 preselected issue #5 windows."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from video_plots import (
    COLORS,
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

ROOT = Path("transfer_results")
EXAMPLES = Path("video_results/examples.json")
MODEL = "Channel Transformer"
PAIR = ("A09", "B09")
CONTRAST = ("A12", "B04")
CONDITIONS = {"A": "positions", "B": "tape"}


def read_examples(path):
    examples = json.loads(path.read_text())
    by_id = {e["id"]: e for e in examples}
    ids = {f"{c}{n:02d}" for c in CONDITIONS for n in range(1, 13)}
    if set(by_id) != ids or len(examples) != len(ids):
        raise ValueError("Expected 24 distinct frozen example IDs")
    for code, condition in CONDITIONS.items():
        subset = [e for n, e in by_id.items() if n.startswith(code)]
        if any(e["condition"] != condition for e in subset):
            raise ValueError(f"Unexpected condition for group {code}")
        if Counter(e["group"] for e in subset) != {"low": 4, "typical": 4, "high": 4}:
            raise ValueError(f"Incorrect change groups for {condition}")
    for name in PAIR:
        if not by_id[name]["previous"] or by_id[name]["group"] != "high":
            raise ValueError(f"Expected the issue #4 high-change example for {name}")
    return by_id


def read_predictions(path, examples):
    """Translate only the new forecast column into the joint-model plotting style."""
    groups = defaultdict(list)
    for row in read_csv(path):
        groups[row["id"], row["axis"]].append(row)
    if set(groups) != {(name, axis) for name in examples for axis in "XYZ"}:
        raise ValueError("Expected X, Y and Z for every frozen example")
    traces = {}
    for group, records in groups.items():
        rows = sorted(records, key=lambda r: int(r["frame"]))
        np.testing.assert_array_equal(series(rows, "frame"), FRAMES)
        measured = series(rows, "actual")
        origin = measured[29]
        forecasts = {}
        for column, label in (
            ("transformer", "video"),
            ("t13", "t13"),
            ("persistence", "persistence"),
        ):
            forecasts[label] = np.r_[origin, series(rows[30:], column)]
        np.testing.assert_allclose(forecasts["persistence"], origin, atol=0.01)
        traces[group] = dict(history=measured[:30], actual=measured[29:], **forecasts)
    return traces


def draw(path, panels, traces, model):
    paired = len(panels) == 2
    contrast = tuple(e["id"] for e in panels) == CONTRAST
    fig, axes = plt.subplots(
        3,
        len(panels),
        figsize=(15.8 if paired else 13.6, 9.6),
        sharex=True,
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.096 if paired else 0.112,
        right=0.967,
        top=0.69 if contrast else 0.718,
        bottom=0.109,
        wspace=0.20,
        hspace=0.25,
    )
    if contrast:
        title = "Brush and duct tape forecasts"
    elif paired:
        title = "Forecasts after large observed changes"
    else:
        title = (
            f"{panels[0]['id']}   /   {panels[0]['group'].capitalize()} observed change"
        )
    fig.text(
        0.038,
        0.932,
        title,
        color=INK,
        fontsize=22,
        weight="bold",
    )
    fig.text(
        0.967,
        0.938,
        "30 observed   /   50 future   /   Seed 42",
        ha="right",
        fontsize=12,
        color=MUTED,
    )
    labels = {**LABELS, "video": model}
    handles = [
        Line2D([], [], label=labels[k], **key(k), lw=2.1, markevery=[1]) for k in COLORS
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.038, 0.876),
        borderaxespad=0,
        ncol=len(handles),
        labelcolor=INK,
        frameon=False,
        fontsize=12,
        columnspacing=2.4,
    )
    for col, ex in enumerate(panels):
        name = ex["id"]
        left = axes[0, col].get_position().x0
        group = "New position" if ex["condition"] == "positions" else "Unseen material"
        prefix = f"{name}  /  " if paired else ""
        fig.text(
            left,
            0.802,
            f"{prefix}{group}  ·  {OBJECTS[ex['object']]}  ·  Taxel {ex['taxel']}",
            color=INK,
            fontsize=13.5 if paired else 16,
            weight="bold",
        )
        trial = " / ".join(ex["trial"].split("/")[-2:])
        if contrast:
            fig.text(
                left,
                0.731,
                f"{ex['group'].capitalize()} observed change   ·   Percentile {ex['history_percentile']:.1f}",
                color=MUTED,
                fontsize=11.5,
            )
        fig.text(
            left,
            0.763,
            f"XY ({ex['x']}, {ex['y']})   ·   {ex['angle']}°   ·   {trial}   ·   Window start {ex['start_in_trial']}"
            + (
                ""
                if paired
                else f"   ·   Observed change percentile {ex['history_percentile']:.1f}"
            ),
            color=MUTED,
            fontsize=11.5,
        )
        for ax, axis in zip(axes[:, col], "XYZ"):
            style(ax)
            data = traces[name, axis]
            ax.axvspan(0, 50, color=SHADE, zorder=-3)
            ax.axvline(0, color=MUTED, lw=1.2, ls=(0, (2, 2)), zorder=1)
            for k in ("history", "persistence", "t13", "video", "actual"):
                x = FRAMES[:30] if k == "history" else FRAMES[29:]
                ax.plot(
                    x,
                    data[k],
                    **key(k),
                    lw=1.7 if k in ("history", "actual") else 1.55,
                    markevery=(3, 5) if k == "t13" else (5, 5),
                )
            ax.set_xlim(-29, 50)
            ax.set_xticks([-29, -20, -10, 0, 10, 20, 30, 40, 50])
            values = np.concatenate(list(data.values()))
            spread = np.ptp(values)
            pad = max(0.12 * spread, 0.5)
            ax.set_ylim(values.min() - pad, values.max() + pad)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_formatter(
                StrMethodFormatter("{x:,.0f}" if spread >= 4 else "{x:,.1f}")
            )
            ax.set_ylabel(
                axis,
                rotation=0,
                va="center",
                ha="center",
                fontsize=17,
                color=INK,
                weight="bold",
                labelpad=15,
            )
    fig.text(
        0.53,
        0.033,
        "Frames from last observation   ·   Shaded forecast   ·   Sensor counts on independent scales   ·   Zero-based window starts",
        ha="center",
        color=MUTED,
        fontsize=11.5,
    )
    save(fig, path)


def main(root=ROOT, examples_path=EXAMPLES, label=MODEL, contrast=False):
    root = Path(root)
    examples = read_examples(Path(examples_path))
    traces = read_predictions(root / "trajectories.csv", examples)
    if contrast:
        draw(root / "contrast.png", [examples[n] for n in CONTRAST], traces, label)
        return
    for condition in CONDITIONS.values():
        (root / condition).mkdir(exist_ok=True)
    for name, ex in examples.items():
        draw(root / ex["condition"] / f"{name}.png", [ex], traces, label)
    draw(root / "trajectories.png", [examples[name] for name in PAIR], traces, label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Directory containing trajectories.csv and receiving PNGs",
    )
    parser.add_argument(
        "--examples",
        type=Path,
        default=EXAMPLES,
        help="Frozen example IDs and metadata",
    )
    parser.add_argument(
        "--label", default=MODEL, help="Model name for the transformer column"
    )
    parser.add_argument(
        "--contrast",
        action="store_true",
        help="Render only the supplementary brush and tape pair A12/B04",
    )
    args = parser.parse_args()
    main(args.root, args.examples, args.label, args.contrast)
