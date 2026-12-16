"""Plot Runpod width histories and matched training and validation forecasts."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from video_plots import (
    COLORS,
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
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

ROOT = Path("width_results")
WIDTHS = (48, 96, 192)
SEEDS = (42, 43, 44)
FINAL_STEP = 7_464
GROUPS = ("low", "typical", "high")
BLUE, GREEN = COLORS["video"], COLORS["actual"]
ORANGE, PALE = "#AB5013", "#FFF3E5"
FORECASTS = {
    "w48": dict(color=BLUE, marker="o"),
    "w96": dict(color=COLORS["t13"], marker="s"),
    "w192": dict(color="#BC5A07", marker="^"),
}


def read_curve(root, width, seed):
    folder = root / f"w{width}_{seed}"
    config = json.loads((folder / "config.json").read_text())
    chosen = json.loads((folder / "selection.json").read_text())
    rows = [json.loads(r) for r in (folder / "curve.jsonl").read_text().splitlines()]
    if (config["width"], config["seed"], config["i"], config["h"]) != (
        width,
        seed,
        30,
        50,
    ):
        raise ValueError(f"Unexpected model in {folder}")
    steps = np.array([row["step"] for row in rows])
    train, val = (
        np.array([r[split]["mse"] for r in rows]) for split in ("train", "val")
    )
    scores = series(rows, "score")
    i = int(scores.argmin())
    if (
        steps[0] != 0
        or (np.diff(steps) <= 0).any()
        or steps[-1] != FINAL_STEP
        or steps[-1] != chosen["stopped"]
        or steps[i] != chosen["step"]
        or not np.isfinite([train, val]).all()
        or min(train.min(), val.min()) < 0
    ):
        raise ValueError(f"Inconsistent learning curve in {folder}")
    np.testing.assert_allclose(
        [scores[i], val[i]], [chosen["score"], chosen["validation_mse"]]
    )
    return steps, train, val, i, config["params"]


def comparison(root, curves):
    """Plot raw pointwise means at the same steps for every width."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.25))
    fig.subplots_adjust(left=0.089, right=0.97, wspace=0.21, bottom=0.204, top=0.655)
    fig.text(
        0.036,
        0.913,
        "30 → 50    /    Does a wider Transformer fit better?",
        color=INK,
        weight="bold",
        size=21,
    )
    fig.text(
        0.036,
        0.85,
        "Standardized mean squared error   ·   Mean of three seeds   ·   Lower is better",
        color=MUTED,
        size=13,
    )
    step = curves[48, 42][0]
    ticks = [0, 1500, 3000, 4500, 6000, step[-1]]
    lines = []
    with (root / "learning.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "width",
                "params",
                "seed",
                "step",
                "training_probe_mse",
                "validation_mse",
                "selected",
            ]
        )
        for w in WIDTHS:
            for s in SEEDS:
                x, t, v, i, params = curves[w, s]
                np.testing.assert_array_equal(x, step)
                for k, update in enumerate(x):
                    writer.writerow([w, params, s, update, t[k], v[k], int(k == i)])
            for j, ax in enumerate(axes):
                values = np.mean([curves[w, s][1 + j] for s in SEEDS], axis=0)
                opts = FORECASTS[f"w{w}"]
                (line,) = ax.plot(
                    step,
                    values,
                    **opts,
                    lw=2.25,
                    ms=4.5,
                    markevery=(WIDTHS.index(w), 4),
                    label=f"Width {w}   ·   {params:,} parameters",
                )
                ax.scatter(step[-1], values[-1], **opts, s=36, zorder=4)
                if not j:
                    lines.append(line)
    fig.legend(
        handles=lines,
        bbox_to_anchor=(0.026, 0.783),
        loc="center left",
        ncol=3,
        frameon=False,
        labelcolor=INK,
        fontsize=12,
        columnspacing=2,
    )
    for ax, title in zip(
        axes,
        ["Training   ·   8,192 fixed windows", "Validation   ·   14,414 windows"],
        strict=True,
    ):
        style(ax)
        ax.set_title(title, loc="left", size=14, weight="bold", color=INK, pad=12)
        ax.set_ylim(bottom=0)
        ax.set_xlim(-100, step[-1] + 130)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
        ax.set_xlabel("Optimizer updates", fontsize=12, color=INK, labelpad=10)
    fig.text(
        0.036,
        0.038,
        "All nine runs start by repeating the last frame and train for six passes. The panels use different vertical scales.",
        color=MUTED,
        size=11.8,
    )
    save(fig, root / "comparison.png")


def learning(root):
    curves = {(w, s): read_curve(root, w, s) for w in WIDTHS for s in SEEDS}
    comparison(root, curves)
    selected_steps = {}
    xmax = max(x[-1] for x, *_ in curves.values())
    ymax = max(max(t.max(), v.max()) for _, t, v, *_ in curves.values())
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 9.6), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.184, right=0.975, top=0.747, bottom=0.13, wspace=0.11, hspace=0.45
    )
    fig.text(
        0.033,
        0.936,
        "30 → 50   /   Training and validation by width",
        color=INK,
        size=21,
        weight="bold",
    )
    fig.text(
        0.033,
        0.891,
        "Context-only Transformer   ·   Standardized mean squared error   ·   Lower is better",
        color=MUTED,
        size=13,
    )
    handles = [
        Line2D([], [], color=GREEN, lw=2.3, label="Training sample"),
        Line2D([], [], color=BLUE, lw=2.3, label="Validation"),
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            mew=2,
            ms=8,
            mec=ORANGE,
            mfc="white",
            label="Selected checkpoint",
        ),
        Patch(color=PALE, label="Training after selection"),
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.024, 0.84),
        labelcolor=INK,
        ncol=4,
        frameon=False,
        fontsize=12,
    )
    for row, w in enumerate(WIDTHS):
        params = {curves[w, s][-1] for s in SEEDS}
        if len(params) != 1:
            raise ValueError(f"Parameter count mismatch for width {w}")
        rect = axes[row, 0].get_position()
        mid = (rect.y0 + rect.y1) / 2
        fig.text(0.033, mid + 0.012, f"Width {w}", color=INK, size=14.5, weight="bold")
        fig.text(0.033, mid - 0.017, f"{params.pop():,}", color=MUTED, size=12)
        fig.text(0.033, mid - 0.04, "parameters", color=MUTED, size=11.5)
        for col, s in enumerate(SEEDS):
            ax = axes[row, col]
            style(ax)
            x, t, v, i, _ = curves[w, s]
            pick = x[i]
            if s == 42:
                selected_steps[w] = pick
            if row == 0:
                ax.set_title(f"Seed {s}", color=INK, size=14, weight="bold", pad=30)
            ax.text(
                0.0,
                1.07,
                f"Selected {pick:,}",
                color=ORANGE,
                transform=ax.transAxes,
                size=11.5,
            )
            ax.text(
                1.0,
                1.07,
                f"Stop {x[-1]:,}",
                color=MUTED,
                ha="right",
                transform=ax.transAxes,
                size=11.5,
            )
            ax.axvspan(pick, x[-1], color=PALE, zorder=-1)
            ax.axvline(pick, color=ORANGE, ls=(0, (3, 3)), lw=1.1)
            for values, color in [(t, GREEN), (v, BLUE)]:
                ax.plot(x, values, color=color, lw=1.95, marker=".", ms=4.3)
                ax.scatter(
                    pick,
                    values[i],
                    facecolor="white",
                    edgecolor=ORANGE,
                    s=52,
                    lw=1.8,
                    zorder=4,
                )
    ax.set_xlim(-0.015 * xmax, 1.02 * xmax)
    ax.set_ylim(0, 1.06 * ymax)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.text(
        0.58, 0.064, "Optimizer updates", color=INK, weight="bold", ha="center", size=12
    )
    fig.text(
        0.033,
        0.018,
        "8,192 fixed training windows and 14,414 validation windows. Selection balances standardized, raw and per-position error.",
        color=MUTED,
        size=11.5,
    )
    save(fig, root / "learning.png")
    return selected_steps


def read_forecasts(path, examples):
    groups = defaultdict(list)
    for r in read_csv(path):
        groups[r["id"], r["axis"]].append(r)
    if set(groups) != {(e["id"], a) for e in examples for a in "XYZ"}:
        raise ValueError(f"Incomplete or unexpected examples in {path}")
    traces = {}
    for label, records in groups.items():
        rows = sorted(records, key=lambda r: int(r["frame"]))
        np.testing.assert_array_equal(series(rows, "frame"), FRAMES)
        actual = series(rows, "actual")
        data = {"history": actual[:30], "actual": actual[29:]}
        for name in (*FORECASTS, "persistence"):
            if any(row[name] for row in rows[:30]):
                raise ValueError(f"Prediction during observed history in {label}")
            data[name] = np.r_[actual[29], series(rows[30:], name)]
        np.testing.assert_allclose(data["persistence"], actual[29], atol=0.01, rtol=0)
        traces[label] = data
    return traces


def trajectories(root, split, selected_steps):
    examples = json.loads((root / f"{split}_examples.json").read_text())
    if [(e["id"], e["group"]) for e in examples] != [
        (f"{split[0].upper()}{i:02d}", g) for i, g in enumerate(GROUPS, 1)
    ]:
        raise ValueError(f"Expected three {split} windows in increasing motion order")
    selected = read_forecasts(root / f"{split}.csv", examples)
    final = read_forecasts(root / f"final_{split}.csv", examples)
    limits = {}
    for label in selected:
        for field in ("history", "actual", "persistence"):
            np.testing.assert_array_equal(
                selected[label][field], final[label][field], err_msg=f"{label} {field}"
            )
        values = np.concatenate(
            [v for snapshot in (selected, final) for v in snapshot[label].values()]
        )
        pad = max(1, np.ptp(values) * 0.06)
        limits[label] = values.min() - pad, values.max() + pad
    render_xyz(
        root / f"{split}_xyz.png", split, examples, selected, limits, selected_steps
    )
    render_xyz(root / f"final_{split}_xyz.png", split, examples, final, limits)


def render_xyz(path, split, examples, traces, limits, selected_steps=None):
    checkpoint = (
        "Selected by validation" if selected_steps else f"Final step {FINAL_STEP:,}"
    )
    fig, axes = plt.subplots(3, 3, figsize=(15.4, 10.7), sharex=True)
    fig.subplots_adjust(
        left=0.09, right=0.975, top=0.718, bottom=0.107, wspace=0.32, hspace=0.47
    )
    fig.text(
        0.032,
        0.94,
        f"{split.capitalize()} forecasts   /   {checkpoint}",
        color=INK,
        weight="bold",
        size=22,
    )
    fig.text(
        0.97,
        0.944,
        "30 observed   /   50 future   /   Seed 42",
        color=MUTED,
        ha="right",
        size=12,
    )
    fig.text(
        0.032,
        0.896,
        "Matched windows   ·   RMSE in sensor counts over all 50 forecast frames   ·   Bold marks the lowest model RMSE",
        color=MUTED,
        size=12.5,
    )
    handles = [
        Line2D([], [], lw=2, label=label, **key(k))
        for k, label in (
            ("history", "Observed"),
            ("actual", "True future"),
            ("persistence", "Persistence"),
        )
    ]
    for name, opts in FORECASTS.items():
        width = int(name[1:])
        label = f"Width {width}"
        if selected_steps:
            label += f" (step {selected_steps[width]:,})"
        handles.append(Line2D([], [], lw=1.8, ms=5, label=label, **opts))
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.023, 0.845),
        ncol=6,
        frameon=False,
        fontsize=11.5,
        labelcolor=INK,
        columnspacing=1.4,
    )
    for j, ex in enumerate(examples):
        ax = axes[0, j]
        mid = (ax.get_position().x0 + ax.get_position().x1) / 2
        fig.text(
            mid,
            0.797,
            f"{ex['id']}  ·  {ex['group'].capitalize()} motion",
            color=INK,
            weight="bold",
            size=14,
            ha="center",
        )
        fig.text(
            mid,
            0.767,
            f"{OBJECTS[ex['object']]}  ·  Taxel {ex['taxel']}",
            color=MUTED,
            size=12,
            ha="center",
        )
        for i, axis in enumerate("XYZ"):
            ax = axes[i, j]
            style(ax)
            if j == 0:
                ax.set_ylabel(
                    axis,
                    fontsize=16,
                    color=INK,
                    rotation=0,
                    va="center",
                    weight="bold",
                    labelpad=14,
                )
            data = traces[ex["id"], axis]
            ax.axvspan(0, 50, color=SHADE, zorder=-2)
            ax.axvline(0, color=MUTED, ls=(0, (2, 2)), lw=1.1)
            ax.plot(FRAMES[:30], data["history"], **key("history"), lw=1.8)
            ax.plot(FRAMES[29:], data["persistence"], **key("persistence"), lw=1.4)
            rmse = [
                np.sqrt(np.mean((data[name][1:] - data["actual"][1:]) ** 2))
                for name in FORECASTS
            ]
            for n, (name, opts) in enumerate(FORECASTS.items()):
                ax.plot(
                    FRAMES[29:],
                    data[name],
                    markevery=(4 + n * 3, 10),
                    ms=4.2,
                    lw=1.55,
                    **opts,
                )
                ax.text(
                    (n + 0.5) / 3,
                    1.07,
                    f"{name[1:]} · {rmse[n]:,.1f}",
                    ha="center",
                    size=11.5,
                    weight="bold" if rmse[n] == min(rmse) else "normal",
                    color=opts["color"],
                    transform=ax.transAxes,
                )
            ax.plot(FRAMES[29:], data["actual"], **key("actual"), lw=1.7)
            ax.set_ylim(*limits[ex["id"], axis])
            ax.set_xlim(-29, 50)
            ax.set_xticks([-29, -15, 0, 10, 20, 30, 40, 50])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.text(
        0.53,
        0.028,
        "Frame 0 ends observation. Shading marks the forecast period. Each panel keeps the same scale across checkpoints.",
        ha="center",
        color=MUTED,
        size=12,
    )
    save(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    selected_steps = learning(root)
    for split in ("training", "validation"):
        trajectories(root, split, selected_steps)
