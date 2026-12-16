"""Compare 1M, 5M and 20M Transformers on matched 30→50 learning and forecast traces."""

import argparse
import csv
import json

from pathlib import Path

import numpy as np
import five_plots as previous
from million_plots import SPLITS, legend, read_million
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
from width_plots import BLUE, FINAL_STEP, GREEN, ORANGE, PALE, SEEDS
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


LABELS = {**previous.LABELS, "twenty": "20M"}
LINES = {**previous.LINES, "twenty": dict(color="#BF5406", marker="^", lw=2.35, ms=5.1)}
TITLE = "1M, 5M and 20M"


def read_twenty(folder, seed):
    cfg = json.loads((folder / "config.json").read_text())
    choice = json.loads((folder / "selection.json").read_text())
    if (cfg["params"], cfg["i"], cfg["h"], cfg["seed"]) != (20_000_000, 30, 50, seed):
        raise ValueError(f"Unexpected model in {folder}")
    rows = [
        json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()
    ]
    steps = np.array([r["step"] for r in rows])
    train, val = (series([r[k] for r in rows], "mse") for k in ("train", "val"))
    scores = series(rows, "score")
    i = int(scores.argmin())
    if (
        min(train.min(), val.min()) < 0
        or steps[i] != choice["step"]
        or steps[-1] != choice["stopped"]
    ):
        raise ValueError(f"Inconsistent MSE or selection in {folder}")
    np.testing.assert_allclose(
        [scores[i], val[i]], [choice["score"], choice["validation_mse"]]
    )
    return steps, train, val, i, cfg["params"]


def validation_leads(root, one, five):
    """Show the forecast error at each of the 50 leads, using every seed."""
    dirs = {"one": (one, "control"), "five": (five, "scale"), "twenty": (root, "scale")}
    curves = {}
    with (root / "validation_by_lead.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["model", "seed", "checkpoint", "step", "lead", "validation_mse"]
        )
        for key, (parent, kind) in dirs.items():
            for seed in SEEDS:
                folder = parent / f"{kind}_{seed}"
                info = json.loads((folder / "selection.json").read_text())
                rows = {
                    r["step"]: r["val"]
                    for r in map(
                        json.loads, (folder / "curve.jsonl").read_text().splitlines()
                    )
                }
                for stage, step in [("selected", info["step"]), ("final", FINAL_STEP)]:
                    v = rows[step]
                    ys = np.asarray(v["leads"])
                    if ys.shape != (50,) or not np.isfinite(ys).all() or (ys < 0).any():
                        raise ValueError(f"Invalid lead errors in {folder}")
                    np.testing.assert_allclose(ys.mean(), v["mse"], rtol=1e-9)
                    curves[key, stage, seed] = ys
                    for lead, y in enumerate(ys, 1):
                        writer.writerow([LABELS[key], seed, stage, step, lead, y])
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.9), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.964, wspace=0.13, bottom=0.16, top=0.648)
    fig.text(
        0.035,
        0.903,
        "Validation error by forecast frame",
        color=INK,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.035,
        0.840,
        "Standardized MSE   ·   14,414 windows   ·   Mean of seeds 42, 43 and 44   ·   Lower is better",
        color=MUTED,
        fontsize=12.5,
    )
    for ax, stage, title in zip(
        axes,
        ("selected", "final"),
        ("Selected checkpoints", "Final update 7,464"),
        strict=True,
    ):
        style(ax)
        ax.set_title(title, color=INK, weight="bold", loc="left", fontsize=14, pad=8)
        for i, key in enumerate(LABELS):
            values = np.mean([curves[key, stage, s] for s in SEEDS], axis=0)
            ax.plot(
                np.arange(1, 51),
                values,
                label=LABELS[key],
                markevery=(i, 6),
                **LINES[key],
            )
        ax.set_xticks([1, 10, 20, 30, 40, 50])
        ax.set_xlim(0.35, 50.65)
        ax.set_xlabel("Forecast frame", color=INK, fontsize=12, labelpad=8)
    # Let both panels contribute to the shared range before fixing its lower bound.
    axes[0].set_ylim(bottom=0)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.026, 0.777),
        ncol=3,
        frameon=False,
        fontsize=12,
        labelcolor=INK,
    )
    save(fig, root / "validation_by_lead.png")


def load_curves(root, one, five):
    curves = {}
    for seed in SEEDS:
        curves["one", seed] = read_million(one / f"control_{seed}", seed)
        curves["five", seed] = previous.read_five(five / f"scale_{seed}", seed)
        curves["twenty", seed] = read_twenty(root / f"scale_{seed}", seed)
    for steps, *_ in curves.values():
        np.testing.assert_array_equal(steps, [*range(0, FINAL_STEP, 256), FINAL_STEP])
    with (root / "learning.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "params",
                "seed",
                "step",
                "training_probe_mse",
                "validation_mse",
                "selected_checkpoint",
                "final",
            ]
        )
        for (name, seed), (steps, train, val, idx, params) in curves.items():
            for i, step in enumerate(steps):
                writer.writerow(
                    [
                        LABELS[name],
                        params,
                        seed,
                        step,
                        train[i],
                        val[i],
                        int(i == idx),
                        int(step == FINAL_STEP),
                    ]
                )
    return curves


def comparison(root, curves):
    fig, axes = plt.subplots(1, 2, figsize=(14.1, 8.15))
    fig.subplots_adjust(left=0.086, right=0.975, wspace=0.218, bottom=0.375, top=0.692)
    previous.header(
        fig,
        f"{TITLE}   /   Training and validation",
        "Mean standardized MSE across seeds 42, 43 and 44   ·   Lower is better",
    )
    legend(
        fig,
        [
            Line2D([], [], label=f"{LABELS[m]} parameters", **opts)
            for m, opts in LINES.items()
        ],
        0.8,
    )
    for j, (ax, title) in enumerate(
        zip(
            axes,
            ["Training   ·   8,192 fixed windows", "Validation   ·   14,414 windows"],
            strict=True,
        )
    ):
        style(ax)
        ax.set_title(title, loc="left", color=INK, weight="bold", size=14, pad=12)
        for x, desc in ((0.09, "Model"), (0.48, "Selected MSE"), (0.83, "Final MSE")):
            ax.text(
                x,
                -0.422,
                desc,
                transform=ax.transAxes,
                color=MUTED,
                size=11.5,
                ha="center",
            )
        for n, name in enumerate(LABELS):
            fits = [curves[name, s] for s in SEEDS]
            steps = fits[0][0]
            values = np.mean([run[j + 1] for run in fits], axis=0)
            # The individual selection steps need not coincide at the same update.
            chosen = np.mean([run[j + 1][run[3]] for run in fits])
            line = LINES[name]
            ax.plot(steps, values, markevery=(n * 2, 6), **line)
            ax.scatter(
                steps[-1],
                values[-1],
                marker=line["marker"],
                color=line["color"],
                s=36,
                zorder=4,
            )
            for x, desc in (
                (0.09, LABELS[name]),
                (0.48, f"{chosen:.5f}"),
                (0.83, f"{values[-1]:.5f}"),
            ):
                ax.text(
                    x,
                    -0.546 - n * 0.125,
                    desc,
                    color=line["color"],
                    transform=ax.transAxes,
                    size=12.5,
                    weight="bold",
                    ha="center",
                )
        ax.set_xlim(-105, FINAL_STEP + 125)
        ax.set_ylim(bottom=0)
        ax.set_xticks([0, 1500, 3000, 4500, 6000, FINAL_STEP])
        ax.set_xlabel("Optimizer updates", color=INK, size=12, labelpad=9)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    fig.text(
        0.033,
        0.032,
        "Each seed has its own validation-selected checkpoint. All fits finish after six passes. The panels use different vertical scales.",
        color=MUTED,
        size=11.6,
    )
    save(fig, root / "comparison.png")


def learning(root, curves):
    fig, axes = plt.subplots(
        len(LABELS), len(SEEDS), sharex=True, sharey=True, figsize=(14.3, 10.4)
    )
    fig.subplots_adjust(
        left=0.161, right=0.976, bottom=0.123, top=0.697, wspace=0.125, hspace=0.52
    )
    previous.header(
        fig,
        f"{TITLE}   /   Individual runs",
        "Standardized mean squared error by optimizer update   ·   Lower is better",
    )
    legend(
        fig,
        [
            Line2D([], [], color=GREEN, lw=2.25, label="Training sample"),
            Line2D([], [], color=BLUE, lw=2.25, label="Validation"),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                mfc="white",
                ms=8,
                mew=2,
                mec=ORANGE,
                label="Selected checkpoint",
            ),
        ],
        0.81,
    )
    for row, name in enumerate(LABELS):
        mid = sum(axes[row, 0].get_position().intervaly) / 2
        fig.text(0.033, mid, LABELS[name], size=18, color=INK, weight="bold")
        fig.text(0.033, mid - 0.03, "parameters", size=11.5, color=MUTED)
        for col, seed in enumerate(SEEDS):
            ax = axes[row, col]
            style(ax)
            x, train, val, idx, _ = curves[name, seed]
            if row == 0:
                ax.set_title(f"Seed {seed}", weight="bold", size=14, color=INK, pad=30)
            ax.text(
                0,
                1.08,
                f"Step {x[idx]:,}",
                color=ORANGE,
                transform=ax.transAxes,
                size=11.5,
            )
            ax.text(
                1,
                1.08,
                f"Val MSE {val[idx]:.5f}",
                color=MUTED,
                transform=ax.transAxes,
                ha="right",
                size=11.5,
            )
            ax.axvspan(x[idx], x[-1], color=PALE, zorder=-2)
            ax.axvline(x[idx], color=ORANGE, lw=1.1, ls="--")
            for y, color in ((train, GREEN), (val, BLUE)):
                ax.plot(x, y, color=color, lw=1.9, marker=".", ms=4.4)
                ax.scatter(
                    x[idx],
                    y[idx],
                    facecolors="white",
                    edgecolors=ORANGE,
                    s=50,
                    lw=1.8,
                    zorder=4,
                )
    ax.set_xlim(-145, FINAL_STEP + 145)
    ax.set_ylim(bottom=0)
    ax.set_xticks([0, 2500, 5000, FINAL_STEP])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.text(
        0.57, 0.055, "Optimizer updates", color=INK, weight="bold", ha="center", size=12
    )
    fig.text(
        0.033,
        0.018,
        "8,192 fixed training windows and 14,414 validation windows. Shading marks updates after the selected checkpoint.",
        color=MUTED,
        size=11.7,
    )
    save(fig, root / "learning.png")


def read_traces(root, five, split):
    """Keep each 20M forecast aligned with the original 1M and 5M series."""
    examples, traces = previous.read_traces(root, five, split)
    extra = {pair: {} for pair in traces}
    for row in read_csv(root / f"{split}.csv"):
        pair = row["id"], row["axis"]
        frame = int(row["frame"])
        if frame <= 0:
            if row["twenty"]:
                raise ValueError(
                    f"Unexpected 20M prediction in the observed history of {pair}"
                )
        else:
            extra[pair][frame] = float(row["twenty"])
    for pair, frames in extra.items():
        pred = np.array([frames[i] for i in range(1, 51)])
        if not np.isfinite(pred).all():
            raise ValueError(f"Non-finite 20M forecast in {pair}")
        data = traces[pair]
        data["twenty"] = np.r_[data["history"][-1], pred]
    return examples, traces


def trajectories(root, five, split, curves):
    examples, traces = read_traces(root, five, split)
    fig, axes = plt.subplots(3, 3, figsize=(15.4, 10.7), sharex=True)
    fig.subplots_adjust(
        left=0.09, right=0.975, top=0.716, bottom=0.107, wspace=0.33, hspace=0.47
    )
    fig.text(
        0.033,
        0.94,
        f"{SPLITS[split]}   /   {TITLE}",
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
        "Validation-selected checkpoints   ·   50-frame RMSE in sensor counts   ·   Bold marks the lowest error",
        color=MUTED,
        size=12.5,
    )
    handles = [
        Line2D([], [], lw=2, label=text, **key(k))
        for k, text in (("history", "Observed"), ("actual", "True future"))
    ]
    for name in LABELS:
        x, _, _, idx, _ = curves[name, 42]
        handles.append(
            Line2D([], [], **LINES[name], label=f"{LABELS[name]} (step {x[idx]:,})")
        )
    legend(fig, handles, 0.845)
    for col, ex in enumerate(examples):
        mid = sum(axes[0, col].get_position().intervalx) / 2
        fig.text(
            mid,
            0.797,
            f"{ex['id']}   ·   {ex['group'].capitalize()} motion",
            ha="center",
            color=INK,
            weight="bold",
            size=14,
        )
        fig.text(
            mid,
            0.767,
            f"{OBJECTS[ex['object']]}   ·   Taxel {ex['taxel']}",
            ha="center",
            color=MUTED,
            size=12,
        )
        for i, axis in enumerate("XYZ"):
            ax = axes[i, col]
            style(ax)
            if col == 0:
                ax.set_ylabel(
                    axis,
                    size=16,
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
            errors = {
                n: np.sqrt(np.mean((data[n][1:] - data["actual"][1:]) ** 2))
                for n in LABELS
            }
            for k, (name, err) in enumerate(errors.items()):
                ax.plot(
                    FRAMES[29:], data[name], **LINES[name], markevery=(3 + k * 3, 10)
                )
                ax.text(
                    (k + 0.5) / len(LABELS),
                    1.07,
                    f"{LABELS[name]} · {err:,.1f}",
                    color=LINES[name]["color"],
                    weight="bold" if err == min(errors.values()) else "normal",
                    ha="center",
                    size=11.25,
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


def main(root, one, five):
    if len({path.resolve() for path in (root, one, five)}) != 3:
        raise ValueError("Use separate directories for each model size")
    curves = load_curves(root, one, five)
    validation_leads(root, one, five)
    comparison(root, curves)
    learning(root, curves)
    for split in SPLITS:
        trajectories(root, five, split, curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("twenty_results"))
    parser.add_argument("--one", type=Path, default=Path("million_results"))
    parser.add_argument("--five", type=Path, default=Path("five_results"))
    args = parser.parse_args()
    main(args.root, args.one, args.five)
