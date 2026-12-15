"""Plot the joint Transformer regularization follow-up from the two score tables."""

from pathlib import Path

import numpy as np
from video_plots import COLORS, DASH, INK, MUTED, read_csv, save, series, style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import (
    MaxNLocator,
    NullLocator,
    PercentFormatter,
    StrMethodFormatter,
)

ROOT = Path("regularized_results")
SEEDS = (42, 43, 44)
RUNS = ("original", "regularized")
NAMES = {
    "original": "Original joint",
    "regularized": "Regularized joint",
    "t13": "T1 + T3",
}
PALETTE = {
    "original": COLORS["video"],
    "regularized": COLORS["actual"],
    "t13": COLORS["t13"],
}
CONDITIONS = {
    "positions": "A   /   Five familiar objects at new positions",
    "tape": "B   /   Unseen duct tape at familiar poses",
}


def heading(fig, title, note, handles):
    fig.text(0.04, 0.924, title, fontsize=21, color=INK, weight="bold")
    fig.text(
        0.96,
        0.93,
        "30 → 50   /   Seeds 42, 43, 44",
        fontsize=12,
        color=MUTED,
        ha="right",
    )
    fig.text(0.041, 0.872, note, fontsize=12, color=MUTED)
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.041, 0.807),
        frameon=False,
        ncol=len(handles),
        borderaxespad=0,
        fontsize=11.5,
        columnspacing=1.7,
        labelcolor=INK,
    )


def fit(rows, seed, run):
    """'epoch' records equivalent passes, including fractional checkpoints."""
    subset = sorted(
        (r for r in rows if int(r["seed"]) == seed and r["run"] == run),
        key=lambda r: int(r["step"]),
    )
    x = series(subset, "epoch")
    flags = series(subset, "selected")
    train = series(subset, "train_mse")
    val = series(subset, "val_mse")
    if (
        len(x) < 2
        or x[0] < 0
        or (np.diff(x) <= 0).any()
        or not np.isin(flags, (0, 1)).all()
        or flags.sum() != 1
        or min(train.min(), val.min()) <= 0
    ):
        raise ValueError(f"Invalid checkpoints in {run} seed {seed}")
    return x, train, val, int(flags.argmax())


def learning(root):
    rows = read_csv(root / "curves.csv")
    curves = {(s, k): fit(rows, s, k) for s in SEEDS for k in RUNS}
    # Keep the full new runs and the original selection in the same early window.
    end = int(
        np.ceil(
            max(
                2,
                *(curves[s, "regularized"][0][-1] for s in SEEDS),
                *(x[i] for x, _, _, i in curves.values()),
            )
        )
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 7.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.084, right=0.967, top=0.687, bottom=0.301, wspace=0.135)
    handles = [Line2D([], [], lw=3, color=PALETTE[k], label=NAMES[k]) for k in RUNS]
    handles += [
        Line2D([], [], lw=2, color=INK, label="Validation"),
        Line2D([], [], lw=2, color=INK, ls=DASH, label="Training"),
        Line2D([], [], lw=1.8, color=MUTED, ls=":", label="Validation persistence"),
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            ms=8,
            mew=1.8,
            mec=INK,
            mfc="white",
            label="Selected checkpoint",
        ),
    ]
    heading(
        fig,
        "Early training and validation loss",
        "Full validation set for both models   ·   Training MSE uses all 318,303 windows for the original and 8,192 fixed, unaugmented windows for the regularized fit.",
        handles,
    )
    extents = []
    for ax, seed in zip(axes, SEEDS):
        style(ax)
        ax.set_title(f"Seed {seed}", fontsize=14, color=INK, pad=14, weight="bold")
        x, _, v, _ = curves[seed, "original"]
        if x[0] != 0:
            raise ValueError(f"Missing persistence at pass zero for seed {seed}")
        ax.axhline(v[0], color=MUTED, ls=":", lw=1.8, zorder=1)
        for j, k in enumerate(RUNS):
            x, t, v, i = curves[seed, k]
            visible = x <= end
            color = PALETTE[k]
            for values, ls in ((t, DASH), (v, "-")):
                extents.extend(values[visible])
                ax.plot(
                    x[visible],
                    values[visible],
                    color=color,
                    ls=ls,
                    lw=2.1,
                    marker="o",
                    ms=4.8 if k == "original" else 3.5,
                )
            ax.scatter(
                x[i],
                v[i],
                s=102 if k == "original" else 65,
                facecolor="white",
                edgecolor=color,
                lw=2.2,
                zorder=4 + j,
            )
            pos = ax.get_position()
            y = 0.128 - j * 0.045
            fig.text(pos.x0, y, NAMES[k], color=color, weight="bold", fontsize=11.5)
            fig.text(
                pos.x1,
                y,
                f"{x[i]:.3f}    /    {v[i]:.5f}",
                color=INK,
                ha="right",
                fontsize=11.5,
            )
        fig.text(
            ax.get_position().x1,
            0.176,
            "Selected pass    /    Validation MSE",
            color=MUTED,
            ha="right",
            fontsize=10.7,
        )
    ax = axes[0]
    low, high = min(extents) / 1.18, max(extents) * 1.18
    powers = np.arange(np.floor(np.log10(low)), np.ceil(np.log10(high)) + 1)
    ticks = np.outer(10.0**powers, [1, 2, 5]).ravel()
    ticks = ticks[(ticks >= low) & (ticks <= high)]
    ax.set_yscale("log")
    ax.set_yticks(ticks[::2] if len(ticks) > 9 else ticks)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(low, high)
    ax.set_ylabel(
        "MSE   ·   log scale", color=INK, labelpad=10, weight="bold", fontsize=12
    )
    ax.set_xlim(-0.035 * end, 1.035 * end)
    ax.xaxis.set_major_locator(MaxNLocator(7, steps=[1, 2, 2.5, 5, 10]))
    fig.text(
        0.525,
        0.216,
        "Equivalent passes   =   training windows processed / 318,303",
        color=INK,
        ha="center",
        fontsize=12,
    )
    fig.text(
        0.04,
        0.022,
        "Dots mark evaluations with fixed weights. Lines connect recorded values. The original runs continue beyond this view.",
        color=MUTED,
        fontsize=10.6,
    )
    save(fig, root / "learning.png")


def skill(root):
    rows = read_csv(root / "leads.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 7.3), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.076, right=0.966, top=0.681, bottom=0.243, wspace=0.104)
    specs = {
        k: dict(
            color=PALETTE[k],
            lw=2.2,
            marker=m,
            ms=5,
            mec=PALETTE[k],
            mfc="white" if k == "t13" else PALETTE[k],
            mew=1.35,
        )
        for k, m in zip(NAMES, ("o", "^", "s"))
    }
    handles = [
        Line2D([], [], **specs[k], label=name, markevery=[1])
        for k, name in NAMES.items()
    ]
    handles.append(Line2D([], [], ls=DASH, color=MUTED, lw=1.6, label="Persistence"))
    heading(
        fig,
        "Prediction skill by forecast lead",
        "Mean reduction in MSE relative to persistence across three seeds   ·   Negative values indicate higher error",
        handles,
    )
    all_skills = [0.0]
    gaps = False
    for (c, title), ax in zip(CONDITIONS.items(), axes):
        style(ax)
        ax.set_title(title, color=INK, fontsize=13.5, weight="bold", loc="left", pad=15)
        ax.axhline(0, color=MUTED, lw=1.6, ls=DASH)
        box = ax.get_position()
        missing = set()
        for i, k in enumerate(NAMES):
            group = sorted(
                (r for r in rows if r["condition"] == c and r["model"] == k),
                key=lambda r: int(r["lead"]),
            )
            leads = series(group, "lead")
            np.testing.assert_array_equal(leads, np.arange(1, 51))
            v = np.array([float(r["skill_pct"] or "nan") for r in group])
            if np.isinf(v).any():
                raise ValueError(f"Infinite skill for {c}/{k}")
            missing.update(leads[np.isnan(v)])
            all_skills.extend(v[np.isfinite(v)])
            ax.plot(leads, v, **specs[k], markevery=(i * 2, 7))
            center = box.x0 + box.width * (i + 0.5) / 3
            fig.text(
                center,
                0.092,
                NAMES[k],
                color=PALETTE[k],
                weight="bold",
                fontsize=11.5,
                ha="center",
            )
            fig.text(
                center,
                0.044,
                f"{v[-1]:.2f}%" if np.isfinite(v[-1]) else "Undefined",
                color=INK,
                fontsize=13.5,
                ha="center",
                weight="bold",
            )
        if missing:
            gaps = True
            ax.scatter(
                list(missing),
                np.zeros(len(missing)),
                marker="x",
                color="#A63B26",
                s=45,
                zorder=5,
            )
    low, high = min(all_skills), max(all_skills)
    pad = max(4, 0.09 * (high - low))
    for ax in axes:
        ax.axhspan(low - pad, 0, color="#FFF2EC", zorder=-2)
        ax.set_xlabel("Forecast lead in frames", color=MUTED, fontsize=11.5, labelpad=8)
    axes[0].set_ylim(low - pad, high + pad)
    axes[0].set_xlim(0.5, 50.5)
    axes[0].set_xticks([1, *range(5, 51, 5)])
    axes[0].yaxis.set_major_locator(MaxNLocator(7))
    axes[0].yaxis.set_major_formatter(PercentFormatter(100))
    fig.text(
        0.52,
        0.137,
        "SKILL AT FRAME 50" + ("    ·    ×  UNDEFINED SKILL" if gaps else ""),
        color=MUTED,
        fontsize=10.5,
        weight="bold",
        ha="center",
    )
    save(fig, root / "skill.png")


def main(root=ROOT):
    root = Path(root)
    learning(root)
    skill(root)


if __name__ == "__main__":
    main()
