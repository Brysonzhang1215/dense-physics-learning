"""Unsmoothed full-split loss at one fixed set of weights per measurement."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D

ROOT = Path("debug_results")
INK = "#142b40"
TEAL = "#007d82"
ORANGE = "#bb4e1b"
MUTED = "#5b697a"
plt.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#cbd4df",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def read(folder, name="curve"):
    return [
        json.loads(x)
        for x in (ROOT / folder / (name + ".jsonl")).read_text().splitlines()
    ]


def layout(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5eaef", lw=0.85)
    ax.tick_params(pad=7)


def overview():
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.7), dpi=165)
    fig.subplots_adjust(left=0.066, right=0.975, top=0.71, bottom=0.20, wspace=0.20)
    fig.text(
        0.04,
        0.91,
        "Learning to forecast tactile changes",
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.84,
        "Full-split mean squared error × 1,000    /    Lower is better",
        fontsize=11,
        color=MUTED,
    )
    handles = [
        Line2D([0], [0], color=c, lw=2.5, ls=ls, label=s)
        for c, ls, s in [
            (TEAL, "-", "Training"),
            (ORANGE, "-", "Validation"),
            (MUTED, "--", "Copy last reading · validation"),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.901),
        ncol=3,
        frameon=False,
        fontsize=10,
        columnspacing=1.35,
    )
    for ax, n, label in zip(
        axs,
        ["shared_A", "shared_B"],
        ["A   ·   50 frames → 25", "B   ·   30 frames → 10"],
    ):
        rows = read(n)
        best = rows[-1]["best_epoch"]
        epochs = [r["epoch"] for r in rows]
        base = rows[0]["val"]["mse"] * 1000
        ax.axhline(base, ls="--", color=MUTED, lw=1.5)
        for k, c in [("train", TEAL), ("val", ORANGE)]:
            v = np.array([r[k]["mse"] for r in rows]) * 1000
            ax.plot(epochs, v, "o-", ms=3, lw=2, color=c)
        ax.scatter(
            [best], [v[best]], s=64, color=ORANGE, edgecolor="white", lw=1.4, zorder=4
        )
        ax.annotate(
            f"{100*(1-v[best]/base):.1f}% lower\nat epoch {best}",
            (best, v[best]),
            xytext=(best, base * 0.72),
            ha="center",
            color=ORANGE,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 1, "shrinkB": 7},
        )
        ax.set_title(label, loc="left", fontsize=13, fontweight="bold", pad=9)
        ax.set(xlim=(-0.5, max(epochs) + 0.5), ylim=(0, base * 1.10), xlabel="Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        layout(ax)
    fig.text(
        0.04,
        0.035,
        "Shared temporal network   /   3,210 training grasps   /   130 validation grasps   /   Seed 42   /   Unsmoothed, including epoch 0",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(ROOT / "loss.png")
    plt.close(fig)


def zoom():
    # All logged observations through the end of the first epoch and beyond.
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.6), dpi=165)
    fig.subplots_adjust(left=0.064, right=0.98, top=0.73, bottom=0.21, wspace=0.17)
    fig.text(
        0.04,
        0.91,
        "When does the model start learning?",
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.84,
        "30 frames → 10   /   Mean squared error × 1,000   /   All training and validation windows at every point",
        color=MUTED,
    )
    for ax, name, seed in zip(axs, ["repeat43", "repeat44"], [43, 44]):
        layout(ax)
        log = read(name)
        early = read(name, "early")
        for k, c, label in [("val", ORANGE, "Validation"), ("train", TEAL, "Training")]:
            pts = sorted(
                [(r["step"], r[k]["mse"] * 1000) for r in log]
                + [(r["step"], r[k] * 1000) for r in early]
            )
            x, y = zip(*pts)
            ax.plot(x, y, "o-", c=c, lw=2, ms=3.6, label=label)
        ax.set_xscale("symlog", linthresh=10, base=10)
        ax.set_xticks(
            [0, 10, 100, 1000, 10000, 40000], ["0", "10", "100", "1k", "10k", "40k"]
        )
        ax.set_xlim(-0.5, 52000)
        ax.set_ylim(0, 6.55)
        ax.axvline(log[1]["step"], ls=":", lw=1.25, c=MUTED)
        ax.text(
            log[1]["step"] * 0.87,
            5.63,
            "End of epoch 1",
            ha="right",
            fontsize=10,
            color=MUTED,
        )
        ax.set_xlabel("Optimiser updates")
        ax.set_title(f"Seed {seed}", loc="left", fontsize=13, fontweight="bold")
    axs[1].legend(loc="upper right", frameon=False, fontsize=10)
    fig.text(
        0.04,
        0.04,
        "The horizontal axis is linear through update 10, then logarithmic. Each dot is a measured loss. No smoothing.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(ROOT / "updates.png")
    plt.close(fig)


if __name__ == "__main__":
    overview()
    zoom()
