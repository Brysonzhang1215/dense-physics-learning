"""Plot transfer to new positions, coverings and objects for both Transformers."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from long_plot import BASE, GRAY, INK, LINE, TRAIN, VALID

ROOT = Path("debug_results/material")
GROUPS = [
    ("wood", "Bare wood", "New positions"),
    ("paper", "Baking paper", "New positions"),
    ("tape_familiar", "Duct tape", "Familiar positions"),
    ("tape_new", "Duct tape", "New positions"),
    ("metal", "Metal bar", "Unseen object"),
]


def reductions(horizon, group):
    """Compute ratios of pooled errors, not averages of per-window ratios."""
    path = ROOT / f"h{horizon}" / f"{group}.json"
    data = json.loads(path.read_text())
    model, baseline = (data[k] for k in ("trained", "persistence"))
    ids = set(model["trial_errors"])
    if not ids or ids != set(baseline["trial_errors"]):
        raise ValueError(f"Mismatched grasps in {path}")
    leads = np.array([d["normal_mse"]["lead"] for d in (model, baseline)])
    overall = np.array([model["mse"], baseline["mse"]])
    if leads.shape != (2, horizon) or not np.all(leads[1] > 0):
        raise ValueError(f"Invalid per-frame errors in {path}")
    np.testing.assert_allclose(leads.mean(axis=1), overall, rtol=1e-4)
    errors = np.column_stack((overall, leads[:, -1]))
    return ids, 100 * (1 - errors[0] / errors[1])


def main():
    scores = []
    counts = []
    for key, _, _ in GROUPS:
        short, a = reductions(30, key)
        long, b = reductions(50, key)
        if short != long:
            raise ValueError(f"Different grasps across horizons for {key}")
        counts.append(len(short))
        scores.append([a, b])
    scores = np.array(scores)
    low, high = min(0, scores.min()), max(0, scores.max())
    span = max(high - low, 1)
    limits = (
        low - span * (0.29 if low < 0 else 0.01),
        high + span * (0.24 if high > 0 else 0.01),
    )

    plt.rcParams.update(
        {
            "font.size": 11.5,
            "text.color": INK,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "xtick.color": GRAY,
            "xtick.major.size": 0,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.1, 7.65), dpi=175)
    top, bottom = 0.726, 0.204
    fig.subplots_adjust(left=0.289, right=0.976, bottom=bottom, top=top, wspace=0.16)
    fig.text(
        0.035,
        0.927,
        "Transformer forecasts on new surfaces and positions",
        size=19,
        weight="bold",
    )
    fig.text(
        0.035,
        0.874,
        "Each model takes 30 input frames. Training used only bare wood and wood wrapped in baking paper.",
        color=GRAY,
        size=12.5,
    )
    fig.text(
        0.035,
        0.81,
        "Normalised MSE reduction vs repeating the last reading",
        size=13.5,
        weight="bold",
    )
    row_height = (top - bottom) / len(GROUPS)
    for i, (key, surface, condition) in enumerate(GROUPS):
        mid = top - (i + 0.5) * row_height
        if key == "tape_familiar":
            fig.add_artist(
                Rectangle(
                    (0.015, mid - row_height * 0.49),
                    0.97,
                    row_height * 0.98,
                    transform=fig.transFigure,
                    facecolor="#eaf2fa",
                    edgecolor="none",
                    zorder=-1,
                )
            )
        fig.text(0.035, mid + 0.008, surface, weight="bold", size=13)
        fig.text(
            0.035,
            mid - 0.024,
            f"{condition} · {counts[i]} grasps",
            color=GRAY,
            size=10.5,
        )

    y = np.arange(len(GROUPS))
    for panel, (ax, title) in enumerate(
        zip(axes, ("All forecast frames", "Final frame only"))
    ):
        ax.patch.set_visible(False)
        ax.set_title(title, fontsize=13.5, pad=12)
        ax.set(xlim=limits, ylim=(len(GROUPS) - 0.5, -0.5), yticks=[])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.tick_params(pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LINE, lw=0.8)
        ax.axvline(0, color=BASE, lw=1.2)
        for model, (horizon, color) in enumerate(((30, TRAIN), (50, VALID))):
            values = scores[:, model, panel]
            locations = y + (model - 0.5) * 0.35
            ax.barh(
                locations,
                values,
                height=0.25,
                color=color,
                label=f"{horizon} frames ahead",
            )
            for where, value in zip(locations, values):
                sign = 1 if value >= 0 else -1
                ax.annotate(
                    f"{value:.1f}%".replace("-", "−"),
                    (value, where),
                    xytext=(sign * 4, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left" if sign > 0 else "right",
                    weight="bold",
                    size=10.5,
                    color=color,
                )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=2,
        frameon=False,
        loc="center right",
        bbox_to_anchor=(0.987, 0.82),
        handlelength=1.1,
        columnspacing=1.3,
        handletextpad=0.5,
    )
    fig.text(
        0.035,
        0.101,
        "The shaded row tests a new covering at matched grasp positions on wooden bars.",
        color=INK,
        size=11.5,
    )
    fig.text(
        0.035,
        0.052,
        "Positive values mean lower error. The final frame is step 30 or 50 of each forecast.",
        color=GRAY,
        size=11.5,
    )
    fig.savefig(ROOT / "transfer.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
