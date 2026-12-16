"""Display matched changes against each seed's tactile-only reference."""

from pathlib import Path
import numpy as np
from video_plots import read_csv, save, INK, MUTED, GRID
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path("grasp_results")
LABELS = {"context": "Context", "loss": "Loss", "combined": "Both"}
BETTER, WORSE = "#007561", "#B13B30"


def main():
    records = read_csv(ROOT / "metrics.csv")
    values = {(r["condition"], r["arm"], int(r["seed"])): r for r in records}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.6))
    fig.subplots_adjust(left=0.14, right=0.976, top=0.742, bottom=0.154, wspace=0.46)
    fig.text(
        0.035,
        0.924,
        "How each change affected 50-frame error",
        size=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.86,
        "MSE relative to the same seed’s tactile-only Transformer",
        size=12,
        color=MUTED,
    )
    fig.text(
        0.965,
        0.86,
        "Lower error  ←     0     →  Higher error",
        size=12,
        color=INK,
        ha="right",
    )
    for ax, (role, title) in zip(
        axes,
        [("positions", "A   Unseen positions"), ("tape", "B   Unseen duct tape")],
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=14, color=INK, size=15, weight="bold")
        ax.set_xlim(-35, 35)
        ax.set_ylim(11, -1)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.set_xticks([-30, -20, -10, 0, 10, 20, 30])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.tick_params(axis="x", labelsize=10, color=GRID, labelcolor=MUTED)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.axvline(0, color=MUTED, lw=1)
        for i, (arm, label) in enumerate(LABELS.items()):
            if i:
                ax.axhline(4 * i - 1, color=GRID, lw=0.9)
            ax.text(
                -0.18,
                4 * i + 1,
                label,
                color=INK,
                fontsize=11,
                weight="bold",
                ha="right",
                va="center",
                transform=ax.get_yaxis_transform(),
            )
            for j, seed in enumerate((42, 43, 44)):
                y = 4 * i + j
                a, b = [float(values[role, k, seed]["mse"]) for k in (arm, "baseline")]
                delta = 100 * (a / b - 1)
                color = BETTER if delta < 0 else WORSE
                ax.text(
                    -0.04,
                    y,
                    str(seed),
                    transform=ax.get_yaxis_transform(),
                    color=MUTED,
                    size=10,
                    ha="right",
                    va="center",
                )
                ax.barh(y, delta, height=0.5, color=color)
                ax.text(
                    delta + np.sign(delta) * 0.8,
                    y,
                    f"{delta:+.1f}%".replace("-", "−"),
                    color=color,
                    fontsize=10.5,
                    ha="right" if delta < 0 else "left",
                    va="center",
                )
    fig.text(
        0.035,
        0.037,
        "Rows show training seeds 42, 43 and 44. Each bar compares all eligible windows in one test. Negative values favour the variant.",
        size=10.4,
        color=MUTED,
    )
    save(fig, ROOT / "paired.png")


if __name__ == "__main__":
    main()
