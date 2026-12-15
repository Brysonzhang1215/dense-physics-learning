"""Show fixed-weight training and validation losses for all six matched fits."""

import numpy as np
from video_plots import COLORS, INK, LABELS, MUTED, ROOT, key, save, style
from video_train import SEEDS, history
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator, StrMethodFormatter

MODELS = ("video", "t13")


def read_fit(name):
    rows = history(name)
    epochs = np.array([r["epoch"] for r in rows])
    np.testing.assert_array_equal(epochs, np.arange(len(rows)))
    scores = {k: np.array([r[k]["mse"] for r in rows]) for k in ("train", "val")}
    if not all(
        np.isfinite(values).all() and values.min() > 0 for values in scores.values()
    ):
        raise ValueError(f"Expected positive finite losses for {name}")
    selected = rows[-1]["best_epoch"]
    if selected != 1 + scores["val"][1:].argmin() or epochs[-1] != min(
        30, selected + 10
    ):
        raise ValueError(f"Check stopping time and validation selection for {name}")
    return dict(epoch=epochs, selected=selected, **scores)


def validation_scale(axes, values):
    """Use one logarithmic scale across all seeds, labelled directly in MSE."""
    lo, hi = min(values) / 1.15, max(values) * 1.15
    levels = np.arange(np.floor(np.log10(lo)), np.ceil(np.log10(hi)) + 1)
    ticks = np.outer(10.0**levels, [1, 2, 5]).ravel()
    ticks = ticks[(ticks >= lo) & (ticks <= hi)]
    axes.set_yscale("log")
    axes.set_yticks(ticks)
    axes.yaxis.set_minor_locator(NullLocator())
    axes.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    axes.set_ylim(lo, hi)


def main(root=ROOT):
    """Load every completed fit before writing the single diagnostic figure."""
    fits = {
        (seed, kind): read_fit(f"{kind}_{seed}") for seed in SEEDS for kind in MODELS
    }
    last = max(fit["epoch"][-1] for fit in fits.values())
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.1), sharex=True, sharey="row")
    fig.subplots_adjust(
        left=0.102, bottom=0.207, right=0.969, top=0.737, hspace=0.19, wspace=0.11
    )
    fig.text(
        0.042,
        0.932,
        "Training and validation loss by seed",
        size=22,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.959,
        0.938,
        "30 → 50    /    Five training objects",
        color=MUTED,
        ha="right",
        size=12,
    )
    fig.text(
        0.043,
        0.886,
        "Full-window MSE with weights held fixed at each epoch    ·    Epoch 0 repeats the last reading    ·    Lower is better",
        color=MUTED,
        fontsize=12,
    )
    legend = [
        Line2D([], [], label=LABELS[k], **key(k), lw=2.3, markevery=[1])
        for k in (*MODELS, "persistence")
    ]
    legend.append(
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            markerfacecolor="white",
            markeredgecolor=INK,
            markeredgewidth=1.9,
            ms=8,
            label="Selected validation minimum",
        )
    )
    fig.legend(
        handles=legend,
        loc="center left",
        bbox_to_anchor=(0.043, 0.838),
        borderaxespad=0,
        ncol=4,
        frameon=False,
        labelcolor=INK,
        fontsize=12,
        columnspacing=2.4,
    )

    for col, seed in enumerate(SEEDS):
        top, bottom = axes[:, col]
        top.set_title(f"Seed {seed}", fontsize=14, weight="bold", color=INK, pad=12)
        bottom.set_xlabel("Epoch", color=MUTED, fontsize=11, labelpad=6)
        for ax, metric in ((top, "train"), (bottom, "val")):
            style(ax)
            reference = [fits[seed, k][metric][0] for k in MODELS]
            np.testing.assert_allclose(reference, reference[0], rtol=2e-4)
            ax.axhline(reference[0], **key("persistence"), lw=1.4, zorder=1)
            for kind in MODELS:
                f = fits[seed, kind]
                values = f[metric]
                ax.plot(
                    f["epoch"],
                    values,
                    **key(kind),
                    lw=2,
                    markevery=(0, 2),
                    zorder=2,
                )
                if metric == "val":
                    best = f["selected"]
                    ax.scatter(
                        best,
                        values[best],
                        s=95,
                        edgecolor=COLORS[kind],
                        lw=2.1,
                        facecolor="white",
                        zorder=4,
                    )
        for i, kind in enumerate(MODELS):
            f = fits[seed, kind]
            best = f["selected"]
            left, right = bottom.get_position().x0, bottom.get_position().x1
            y = 0.089 - i * 0.041
            fig.text(
                left, y, LABELS[kind], color=COLORS[kind], size=11.2, weight="bold"
            )
            fig.text(
                right,
                y,
                f"Epoch {best}   ·   {f['val'][best]:.5f}",
                ha="right",
                color=INK,
                size=11.2,
            )

    train, val = axes[:, 0]
    train.set_ylabel("Training MSE", color=INK, weight="bold", labelpad=11, fontsize=12)
    train.set_ylim(0, 1.1 * max(fit["train"].max() for fit in fits.values()))
    train.yaxis.set_major_locator(MaxNLocator(5))
    val.set_ylabel(
        "Validation MSE   ·   log scale",
        color=INK,
        weight="bold",
        labelpad=15,
        fontsize=12,
    )
    validation_scale(val, np.concatenate([f["val"] for f in fits.values()]))
    val.set_xlim(-0.4, last + 0.45)
    val.set_xticks(range(0, last + 1, 5 if last >= 20 else 3))
    save(fig, root / "learning.png")


if __name__ == "__main__":
    main()
