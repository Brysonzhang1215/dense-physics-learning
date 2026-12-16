"""Render the 1M study's learning curves and paired 30→50 sensor forecasts."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from video_plots import (
    FRAMES,
    INK,
    MUTED,
    OBJECTS,
    SHADE,
    key,
    read_csv,
    save,
    series,
    style,
)
from width_plots import (
    BLUE,
    FINAL_STEP,
    FORECASTS,
    GREEN,
    ORANGE,
    PALE,
    SEEDS,
    read_curve,
)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


NAMES = {
    "w48": "Width 48",
    "w192": "Width 192",
    "control": "Original 1M",
    "ema": "Averaged 1M",
    "gain": "Augmented 1M",
}
SPLITS = {
    "training": "Training",
    "validation": "Validation",
    "positions": "Unseen positions",
    "tape": "Unseen duct tape",
}
ACCENT = "#A11068"
MODELS = {
    "w48": dict(**FORECASTS["w48"], lw=1.7),
    "w192": dict(**FORECASTS["w192"], lw=1.7),
    "control": dict(color=MUTED, marker="D", lw=1.8, ls=(0, (4, 2))),
    "million": dict(color=ACCENT, marker="s", lw=2.55),
}


def label(name):
    return NAMES.get(name, name.replace("_", " ").title())


def read_million(folder, seed):
    config = json.loads((folder / "config.json").read_text())
    choice = json.loads((folder / "selection.json").read_text())
    rows = [
        json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()
    ]
    steps = np.array([r["step"] for r in rows])
    train, val = (series([r[k] for r in rows], "mse") for k in ("train", "val"))
    scores = series(rows, "score")
    i = int(scores.argmin())
    if (
        (config["params"], config["i"], config["h"], config["seed"])
        != (1_000_000, 30, 50, seed)
        or min(train.min(), val.min()) < 0
        or steps[-1] != choice["stopped"]
        or steps[i] != choice["step"]
    ):
        raise ValueError(f"Unexpected 1M model or validation selection in {folder}")
    np.testing.assert_allclose(
        [scores[i], val[i]], [choice["score"], choice["validation_mse"]]
    )
    return steps, train, val, i, config["params"]


def load_curves(root, prior):
    frozen = json.loads((root / "frozen.json").read_text())
    recipes, winner = list(frozen["recipes"]), frozen["selected_recipe"]
    if (
        "control" not in recipes
        or winner not in recipes
        or len(recipes) != len(set(recipes))
    ):
        raise ValueError("Missing or duplicate 1M recipe")
    curves = {(f"w{w}", s): read_curve(prior, w, s) for w in (48, 192) for s in SEEDS}
    for name in recipes:
        for s in SEEDS:
            curves[name, s] = read_million(root / f"{name}_{s}", s)
    steps = curves["w48", 42][0]
    for x, *_ in curves.values():
        np.testing.assert_array_equal(x, steps)
    with (root / "learning.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "params",
                "seed",
                "step",
                "training_probe_mse",
                "validation_mse",
                "selected_checkpoint",
                "selected_recipe",
            ]
        )
        for (name, s), (x, t, v, i, params) in curves.items():
            for k, step in enumerate(x):
                writer.writerow(
                    [
                        name,
                        params,
                        s,
                        step,
                        t[k],
                        v[k],
                        int(k == i),
                        int(name == winner),
                    ]
                )
    return curves, recipes, winner


def legend(fig, handles, y, size=12):
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.023, y),
        ncol=len(handles),
        frameon=False,
        labelcolor=INK,
        fontsize=size,
        columnspacing=1.6,
        handletextpad=0.6,
    )


def comparison(root, curves, winner):
    """Align unsmoothed training and validation averages by optimizer update."""
    names = list(dict.fromkeys(["w48", "w192", "control", winner]))
    fig, axes = plt.subplots(1, 2, figsize=(13.7, 6.9))
    fig.subplots_adjust(left=0.085, right=0.972, wspace=0.21, bottom=0.266, top=0.673)
    fig.text(
        0.033,
        0.92,
        "1M Transformer   /   Training and validation",
        color=INK,
        size=22,
        weight="bold",
    )
    fig.text(
        0.968, 0.925, "30 observed   ·   50 forecast", ha="right", color=MUTED, size=12
    )
    fig.text(
        0.033,
        0.862,
        "Standardized MSE by optimizer update   ·   Mean of seeds 42, 43 and 44   ·   Lower is better",
        color=MUTED,
        size=13,
    )
    handles = []
    for j, (ax, title) in enumerate(
        zip(
            axes,
            ["Training   ·   8,192 fixed windows", "Validation   ·   14,414 windows"],
            strict=True,
        )
    ):
        style(ax)
        ax.set_title(title, loc="left", fontsize=14, color=INK, weight="bold", pad=13)
        for n, name in enumerate(names):
            x = curves[name, 42][0]
            y = np.mean([curves[name, s][j + 1] for s in SEEDS], axis=0)
            opts = MODELS["million" if name == winner else name]
            (line,) = ax.plot(
                x,
                y,
                **opts,
                ms=4.5,
                markevery=(n, 5),
                label=label(name) + ("  ·  selected" if name == winner else ""),
            )
            if j == 0:
                handles.append(line)
            ax.scatter(
                x[-1], y[-1], s=33, color=opts["color"], marker=opts["marker"], zorder=4
            )
            center = (n + 0.5) / len(names)
            ax.text(
                center,
                -0.275,
                label(name),
                fontsize=10.6,
                transform=ax.transAxes,
                ha="center",
                color=opts["color"],
            )
            ax.text(
                center,
                -0.391,
                f"{y[-1]:.5f}",
                transform=ax.transAxes,
                color=opts["color"],
                ha="center",
                fontsize=13,
                weight="bold" if name == winner else "normal",
            )
        ax.set_xlim(-95, FINAL_STEP + 130)
        ax.set_ylim(bottom=0)
        ax.set_xticks([0, 1500, 3000, 4500, 6000, FINAL_STEP])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    legend(fig, handles, 0.793)
    fig.text(
        0.033,
        0.032,
        "Values beneath each panel show mean MSE at update 7,464 after six passes. The panels use different vertical scales.",
        color=MUTED,
        size=11.7,
    )
    save(fig, root / "comparison.png")


def learning(root, curves, recipes, winner):
    """Show each new fit and mark its validation-selected weights."""
    height = 3.45 + 2.11 * len(recipes)
    fig, axes = plt.subplots(
        len(recipes),
        len(SEEDS),
        figsize=(14.8, height),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(
        left=0.212,
        right=0.977,
        bottom=1.23 / height,
        top=1 - 2.33 / height,
        wspace=0.12,
        hspace=0.53,
    )
    fig.text(
        0.033,
        1 - 0.62 / height,
        "1M Transformer   /   Individual runs",
        color=INK,
        size=22,
        weight="bold",
    )
    fig.text(
        0.033,
        1 - 1.07 / height,
        "30 → 50   ·   Standardized MSE by optimizer update   ·   Lower is better",
        color=MUTED,
        size=13,
    )
    legend(
        fig,
        [
            Line2D([], [], color=GREEN, lw=2.4, label="Training sample"),
            Line2D([], [], color=BLUE, lw=2.4, label="Validation"),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                ms=8,
                mew=2,
                mec=ORANGE,
                mfc="white",
                label="Selected checkpoint",
            ),
        ],
        1 - 1.51 / height,
    )
    for row, recipe in enumerate(recipes):
        mid = sum(axes[row, 0].get_position().intervaly) / 2
        fig.text(
            0.033,
            mid,
            label(recipe),
            size=14,
            weight="bold",
            color=ACCENT if recipe == winner else INK,
        )
        if recipe == winner:
            fig.text(
                0.033, mid - 0.26 / height, "Validation choice", color=ACCENT, size=11.5
            )
        for col, seed in enumerate(SEEDS):
            ax = axes[row, col]
            style(ax)
            x, t, v, i, _ = curves[recipe, seed]
            if row == 0:
                ax.set_title(f"Seed {seed}", color=INK, size=14, weight="bold", pad=28)
            ax.text(
                0,
                1.08,
                f"Step {x[i]:,}",
                color=ORANGE,
                transform=ax.transAxes,
                fontsize=11.5,
            )
            ax.text(
                1,
                1.08,
                f"Val MSE {v[i]:.5f}",
                ha="right",
                color=MUTED,
                transform=ax.transAxes,
                fontsize=11.5,
            )
            ax.axvspan(x[i], x[-1], color=PALE, zorder=-2)
            ax.axvline(x[i], color=ORANGE, lw=1.1, ls="--")
            for y, color in ((t, GREEN), (v, BLUE)):
                ax.plot(x, y, color=color, lw=1.9, marker=".", ms=4.3)
                ax.scatter(
                    x[i],
                    y[i],
                    s=55,
                    edgecolors=ORANGE,
                    facecolors="white",
                    lw=1.9,
                    zorder=4,
                )
    ax.set_ylim(bottom=0)
    ax.set_xlim(-120, FINAL_STEP + 130)
    ax.set_xticks([0, 2500, 5000, FINAL_STEP])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.text(
        0.59,
        0.54 / height,
        "Optimizer updates",
        ha="center",
        color=INK,
        size=12,
        weight="bold",
    )
    fig.text(
        0.033,
        0.14 / height,
        "8,192 fixed training windows and 14,414 validation windows. Shading marks updates after the selected checkpoint.",
        color=MUTED,
        size=11.7,
    )
    save(fig, root / "learning.png")


def read_traces(root, split):
    examples = json.loads((root / f"{split}_examples.json").read_text())
    groups = defaultdict(list)
    for row in read_csv(root / f"{split}.csv"):
        groups[row["id"], row["axis"]].append(row)
    if (
        len(examples) != 3
        or len(groups) != 9
        or set(groups) != {(ex["id"], axis) for ex in examples for axis in "XYZ"}
    ):
        raise ValueError(f"Expected three XYZ windows in {split}")
    traces = {}
    for pair, rows in groups.items():
        rows.sort(key=lambda r: int(r["frame"]))
        np.testing.assert_array_equal(series(rows, "frame"), FRAMES)
        actual = series(rows, "actual")
        data = {"history": actual[:30], "actual": actual[29:]}
        for name in ("w48", "w192", "million", "persistence"):
            if any(r[name] for r in rows[:30]):
                raise ValueError(f"Forecast in the observed history of {pair}")
            data[name] = np.r_[actual[29], series(rows[30:], name)]
        np.testing.assert_allclose(data["persistence"], actual[29], atol=0.01, rtol=0)
        traces[pair] = data
    return examples, traces


def trajectories(root, split, winner, curves):
    examples, traces = read_traces(root, split)
    fig, axes = plt.subplots(3, 3, figsize=(15.4, 10.7), sharex=True)
    fig.subplots_adjust(
        left=0.09, right=0.975, top=0.716, bottom=0.107, wspace=0.33, hspace=0.47
    )
    fig.text(
        0.033,
        0.94,
        f"{SPLITS[split]}   /   {label(winner)}",
        color=INK,
        size=22,
        weight="bold",
    )
    fig.text(
        0.97,
        0.944,
        "30 observed   ·   50 forecast   ·   Seed 42",
        color=MUTED,
        ha="right",
        size=12,
    )
    fig.text(
        0.033,
        0.896,
        "Validation-selected checkpoints   ·   50-frame RMSE in sensor counts   ·   Bold marks the lowest model error",
        color=MUTED,
        size=12.5,
    )
    handles = [
        Line2D([], [], lw=2, label=title, **key(k))
        for k, title in [
            ("history", "Observed"),
            ("actual", "True future"),
            ("persistence", "Persistence"),
        ]
    ]
    for model in ("w48", "w192", "million"):
        recipe = winner if model == "million" else model
        x, _, _, i, _ = curves[recipe, 42]
        handles.append(
            Line2D(
                [], [], **MODELS[model], ms=5, label=f"{label(recipe)} (step {x[i]:,})"
            )
        )
    legend(fig, handles, 0.845, 11.5)
    for j, example in enumerate(examples):
        mid = sum(axes[0, j].get_position().intervalx) / 2
        fig.text(
            mid,
            0.797,
            f"{example['id']}   ·   {example['group'].capitalize()} motion",
            color=INK,
            weight="bold",
            ha="center",
            size=14,
        )
        fig.text(
            mid,
            0.767,
            f"{OBJECTS[example['object']]}   ·   Taxel {example['taxel']}",
            color=MUTED,
            ha="center",
            size=12,
        )
        for i, axis in enumerate("XYZ"):
            ax = axes[i, j]
            style(ax)
            if j == 0:
                ax.set_ylabel(
                    axis,
                    color=INK,
                    size=16,
                    weight="bold",
                    rotation=0,
                    va="center",
                    labelpad=14,
                )
            data = traces[example["id"], axis]
            ax.axvspan(0, 50, color=SHADE, zorder=-2)
            ax.axvline(0, color=MUTED, ls=(0, (2, 2)), lw=1.1)
            ax.plot(FRAMES[:30], data["history"], **key("history"), lw=1.8)
            ax.plot(FRAMES[29:], data["persistence"], **key("persistence"), lw=1.4)
            rmses = {
                k: np.sqrt(np.mean((data[k][1:] - data["actual"][1:]) ** 2))
                for k in ("w48", "w192", "million")
            }
            for n, (name, rmse) in enumerate(rmses.items()):
                opts = MODELS[name]
                ax.plot(
                    FRAMES[29:], data[name], **opts, ms=4.3, markevery=(3 + n * 3, 10)
                )
                code = "1M" if name == "million" else name[1:]
                ax.text(
                    (n + 0.5) / 3,
                    1.07,
                    f"{code} · {rmse:,.1f}",
                    ha="center",
                    size=11.5,
                    weight="bold" if rmse == min(rmses.values()) else "normal",
                    color=opts["color"],
                    transform=ax.transAxes,
                )
            ax.plot(FRAMES[29:], data["actual"], **key("actual"), lw=1.8)
            ax.set_xlim(-29, 50)
            ax.set_xticks([-29, -15, 0, 10, 20, 30, 40, 50])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.text(
        0.53,
        0.028,
        "Frame 0 is the last observation. Shading marks the forecast period. Each panel has its own vertical scale.",
        color=MUTED,
        ha="center",
        size=12,
    )
    save(fig, root / f"{split}_xyz.png")


def main(root, prior):
    curves, recipes, winner = load_curves(root, prior)
    comparison(root, curves, winner)
    learning(root, curves, recipes, winner)
    for split in SPLITS:
        trajectories(root, split, winner, curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("million_results"))
    parser.add_argument("--prior", type=Path, default=Path("width_results"))
    args = parser.parse_args()
    main(args.root, args.prior)
