"""Training dynamics and per-lead transfer performance on the frozen split."""

import csv
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np

from video_plots import COLORS, INK, MUTED, style, save
from transfer_train import ROOT, SEEDS, folder, read

BLUE, PINK, GREEN = COLORS["video"], COLORS["t13"], COLORS["actual"]


def history():
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8), sharex=True, sharey="row")
    fig.subplots_adjust(
        left=0.092, right=0.967, top=0.743, bottom=0.128, hspace=0.20, wspace=0.14
    )
    fig.text(
        0.04, 0.933, "Channel Transformer training", size=22, weight="bold", color=INK
    )
    fig.text(
        0.04,
        0.888,
        "Fixed 8,192-window training sample and full validation set   /   Selection balances standardized, raw and per-position error",
        size=12,
        color=MUTED,
    )
    legend = [
        Line2D([], [], color=color, lw=2, label=s)
        for color, s in (
            (BLUE, "Validation MSE"),
            (GREEN, "Training MSE"),
            (PINK, "Selection score"),
        )
    ]
    legend.append(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            mfc="white",
            mec=INK,
            mew=2,
            label="Saved checkpoint",
        )
    )
    fig.legend(
        handles=legend,
        loc="center left",
        bbox_to_anchor=(0.032, 0.834),
        ncol=4,
        frameon=False,
        labelcolor=INK,
        fontsize=12,
    )
    for j, seed in enumerate(SEEDS):
        p = folder("robust", seed)
        h = [json.loads(line) for line in (p / "curve.jsonl").read_text().splitlines()]
        x = [r["step"] for r in h]
        i = x.index(read(p / "selection.json")["step"])
        a, b = axes[:, j]
        for ax in (a, b):
            style(ax)
        a.set_title(
            f"Seed {seed}    /    Update {x[i]:,}",
            color=INK,
            fontsize=13,
            weight="bold",
            pad=12,
        )
        for ax, y, col in [
            (a, [r["val"]["mse"] for r in h], BLUE),
            (a, [r["train"]["mse"] for r in h], GREEN),
            (b, [r["score"] for r in h], PINK),
        ]:
            ax.plot(x, y, color=col, lw=2, marker=".", ms=5)
            ax.scatter(
                x[i], y[i], facecolor="white", edgecolor=col, s=85, lw=2, zorder=4
            )
        b.set_xlabel("Optimizer updates", color=INK, labelpad=8)
        b.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axes[0, 0].set_ylabel("Mean squared error", weight="bold", labelpad=12, color=INK)
    axes[1, 0].set_ylabel("Selection score", weight="bold", labelpad=12, color=INK)
    fig.text(
        0.04,
        0.029,
        "Lower is better. A selection score of 1 is equivalent to repeating the last reading. Each line stops at the final validation check.",
        size=11,
        color=MUTED,
    )
    save(fig, ROOT / "learning.png")


def leads():
    with (ROOT / "leads.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.3), sharex=True, sharey="row")
    fig.subplots_adjust(
        left=0.108, right=0.959, top=0.75, bottom=0.111, hspace=0.19, wspace=0.12
    )
    fig.text(
        0.04,
        0.936,
        "How well does the forecast hold up?",
        fontsize=21,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.89,
        "Average across three seeds   /   Accuracy uses ±0.05 training SD   /   Skill measures MSE reduction relative to persistence",
        fontsize=12,
        color=MUTED,
    )
    for j, (c, title) in enumerate(
        (("positions", "A   /   New positions"), ("tape", "B   /   Unseen duct tape"))
    ):
        axes[0, j].set_title(title, color=INK, weight="bold", size=14, pad=14)
        for ax, key in zip(axes[:, j], ("accuracy_005_pct", "skill_pct")):
            style(ax)
            ax.yaxis.set_major_formatter(PercentFormatter(100))
            for k, color, label in (
                ("robust", BLUE, "Channel Transformer"),
                ("t13", PINK, "T1 + T3"),
                ("persistence", MUTED, "Persistence"),
            ):
                subset = [r for r in rows if r["condition"] == c and r["model"] == k]
                y = [
                    np.mean([float(r[key]) for r in subset if int(r["lead"]) == i])
                    for i in range(1, 51)
                ]
                ax.plot(
                    range(1, 51),
                    y,
                    color=color,
                    label=label,
                    lw=2.1 if k != "persistence" else 1.4,
                    linestyle="--" if k == "persistence" else "-",
                    marker={"robust": "o", "t13": "s", "persistence": None}[k],
                    markevery=(4, 5),
                    ms=4,
                )
            ax.set_xlim(1, 50)
            ax.set_xticks([1, 10, 20, 30, 40, 50])
        axes[1, j].set_xlabel("Forecast lead in frames", labelpad=10, color=INK)
    axes[0, 0].set_ylabel("Tolerance accuracy", color=INK, weight="bold", labelpad=10)
    axes[1, 0].set_ylabel("Skill vs persistence", color=INK, weight="bold", labelpad=10)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.032, 0.84),
        ncol=3,
        frameon=False,
        labelcolor=INK,
        fontsize=12,
    )
    save(fig, ROOT / "lead_curves.png")


if __name__ == "__main__":
    history()
    leads()
