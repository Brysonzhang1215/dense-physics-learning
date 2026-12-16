"""Plot the matched 20M runs on the 71 channels shared by both models."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from five_plots import header
from million_plots import legend
from twenty_plots import read_twenty
from video_plots import INK, MUTED, SHADE, save, style
from width_plots import BLUE, FINAL_STEP, GREEN, SEEDS
from y12_summary import MODELS, channel_scores, collect
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter


INDEX = (12 - 1) * 3 + 1
STEPS = np.array([*range(0, FINAL_STEP, 256), FINAL_STEP])
ORANGE = "#BF5406"
SERIES = {
    "training": ("Training without 12Y", GREEN, "s"),
    "removed": ("Validation without 12Y", BLUE, "o"),
    "original": ("Original 20M validation", ORANGE, "^"),
}
PAIRS = (("training", "removed"), ("original", "removed"))
TESTS = {"positions": ("Unseen positions", 44246), "tape": ("Unseen duct tape", 50827)}


def read_run(folder, seed, channels):
    """Recompute validation MSE from channel errors at every recorded step."""
    steps, training, val, selected, _ = read_twenty(folder, seed)
    np.testing.assert_array_equal(steps, STEPS)
    rows = map(json.loads, (folder / "curve.jsonl").read_text().splitlines())
    values = np.array([r["val"]["channels"] for r in rows])
    if (
        values.shape != (len(steps), channels)
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError(f"Invalid channel errors in {folder}")
    np.testing.assert_allclose(values.mean(axis=1), val, rtol=1e-9)
    if channels == 72:
        values = np.delete(values, INDEX, axis=1)
    return training, values.mean(axis=1), selected


def load_curves(root, prior):
    curves, picks = {}, {}
    for seed in SEEDS:
        # The original probe logged only a 72-channel average. Omit that curve.
        _, old_val, old_step = read_run(prior / f"scale_{seed}", seed, 72)
        train, new_val, new_step = read_run(root / f"scale_{seed}", seed, 71)
        np.testing.assert_allclose(new_val[0], old_val[0], rtol=2e-5)
        curves[seed] = dict(training=train, removed=new_val, original=old_val)
        picks[seed] = dict(training=new_step, removed=new_step, original=old_step)
    with (root / "learning.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "seed",
                "step",
                "removed_training_probe_mse",
                "removed_validation_mse",
                "original_validation_mse",
                "removed_selected",
                "original_selected",
            ]
        )
        for seed in SEEDS:
            for i, step in enumerate(STEPS):
                writer.writerow(
                    [
                        seed,
                        step,
                        *(curves[seed][k][i] for k in SERIES),
                        int(i == picks[seed]["removed"]),
                        int(i == picks[seed]["original"]),
                    ]
                )
    return curves, picks


def curve_key(fig, selected=False):
    handles = [
        Line2D([], [], color=c, marker=m, lw=2, ms=5, label=label)
        for label, c, m in SERIES.values()
    ]
    if selected:
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                mfc="white",
                mec=INK,
                mew=2,
                ms=8,
                label="Selected checkpoint",
            )
        )
    legend(fig, handles, 0.797, size=12)


def lines(ax, keys, curves, selected=None):
    style(ax)
    for offset, key in enumerate(keys):
        _, color, marker = SERIES[key]
        y = curves[key]
        ax.plot(
            STEPS,
            y,
            color=color,
            lw=2.05,
            marker=marker,
            ms=4.8,
            markevery=(offset * 2, 5),
        )
        if selected is not None:
            i = selected[key]
            ax.plot(
                STEPS[i],
                y[i],
                marker=marker,
                ms=10 if offset == 0 else 8,
                mec=color,
                mfc="white",
                mew=2,
                zorder=5,
            )
    ax.set_xlim(-140, FINAL_STEP + 140)
    ax.set_xticks([0, 2500, 5000, FINAL_STEP])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    ax.margins(y=0.08)


def comparison(root, curves, picks):
    fig, axes = plt.subplots(1, 2, figsize=(13.9, 7.55), sharey=True)
    fig.subplots_adjust(left=0.086, right=0.97, top=0.667, bottom=0.362, wspace=0.12)
    header(
        fig,
        "20M Transformer   /   Removing sensor 12 Y",
        "Mean standardized MSE on the same 71 channels   ·   Seeds 42, 43 and 44   ·   Lower is better",
    )
    curve_key(fig)
    averages = {k: np.mean([curves[s][k] for s in SEEDS], axis=0) for k in SERIES}
    for ax, keys, label in zip(
        axes,
        PAIRS,
        ("Retrained model", "Validation before and after removal"),
        strict=True,
    ):
        lines(ax, keys, averages)
        ax.set_title(label, color=INK, loc="left", weight="bold", size=14, pad=10)
        ax.set_xlabel("Optimizer updates", size=12, color=INK, labelpad=8)
        for x, title in [(0, "Mean MSE"), (0.70, "Selected"), (0.98, "Final")]:
            ax.text(
                x,
                -0.47,
                title,
                transform=ax.transAxes,
                color=MUTED,
                size=12,
                ha="right" if x else "left",
            )
        for j, k in enumerate(keys):
            label, color, _ = SERIES[k]
            chosen = np.mean([curves[s][k][picks[s][k]] for s in SEEDS])
            for x, value in [
                (0, label),
                (0.70, f"{chosen:.5f}"),
                (0.98, f"{averages[k][-1]:.5f}"),
            ]:
                ax.text(
                    x,
                    -0.615 - j * 0.14,
                    value,
                    transform=ax.transAxes,
                    color=color,
                    size=12,
                    weight="bold",
                    ha="right" if x else "left",
                )
    fig.text(
        0.033,
        0.049,
        "Training uses 8,192 fixed windows. Validation uses 14,414. Each seed has its own selected checkpoint.",
        color=MUTED,
        size=11.5,
    )
    save(fig, root / "comparison.png")


def learning(root, curves, picks):
    fig, axes = plt.subplots(2, 3, figsize=(14.8, 8.95), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.148, right=0.97, top=0.666, bottom=0.15, wspace=0.12, hspace=0.38
    )
    header(
        fig,
        "20M Transformer   /   Learning curves by seed",
        "Standardized MSE on the same 71 channels   ·   8,192 training windows   ·   14,414 validation windows",
    )
    curve_key(fig, selected=True)
    for row, keys in enumerate(PAIRS):
        pos = axes[row, 0].get_position()
        fig.text(
            0.026,
            (pos.y0 + pos.y1) / 2,
            ("Without\n12Y", "Validation")[row],
            size=13,
            color=INK,
            weight="bold",
            va="center",
        )
        for ax, seed in zip(axes[row], SEEDS, strict=True):
            lines(ax, keys, curves[seed], picks[seed])
            if row == 0:
                ax.set_title(f"Seed {seed}", color=INK, size=14, weight="bold", pad=24)
            for j, k in enumerate(keys):
                i = picks[seed][k]
                name = "Train" if k == "training" else "Val"
                value = (
                    f"{name} {curves[seed][k][i]:.5f}"
                    if row == 0
                    else f"Step {STEPS[i]:,}"
                )
                ax.text(
                    j,
                    1.048,
                    value,
                    color=SERIES[k][1],
                    transform=ax.transAxes,
                    size=11,
                    ha="right" if j else "left",
                )
    fig.text(
        0.56, 0.078, "Optimizer updates", color=INK, size=12, weight="bold", ha="center"
    )
    fig.text(
        0.033,
        0.028,
        "Checkpoints were selected using 72 channels for the original model and 71 for the retrained model. All curves show the same 71 channels.",
        color=MUTED,
        size=11.5,
    )
    save(fig, root / "learning.png")


def validation_by_lead(root, leads):
    """Compare the selected runs after replaying both on identical targets."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.2, 6.95))
    fig.subplots_adjust(left=0.088, right=0.966, bottom=0.22, top=0.665, wspace=0.245)
    header(
        fig,
        "20M Transformer   /   Validation by forecast frame",
        "14,414 validation windows   ·   Same 71 channels   ·   Validation-selected checkpoints",
    )
    x = np.arange(1, 51)
    values = {}
    for key, label in MODELS.items():
        by_lead = {
            (r["seed"], r["lead"]): r["validation_mse"]
            for r in leads
            if r["model"] == key
        }
        values[key] = np.array([[by_lead[s, i] for i in x] for s in SEEDS])
        _, c, m = SERIES[key]
        left.plot(
            x,
            values[key].mean(axis=0),
            color=c,
            marker=m,
            label=label,
            markevery=(2 if key == "original" else 0, 5),
            ms=5,
            lw=2.1,
        )
    old, new = values["original"], values["removed"]
    if (old <= 0).any():
        raise ValueError("Cannot compute relative change for a zero original error")
    right.axhline(0, lw=1.1, color=MUTED, ls="--")
    changes = 100 * (1 - new / old)
    right.fill_between(
        x,
        changes.min(axis=0),
        changes.max(axis=0),
        color=BLUE,
        alpha=0.13,
        label="Range across seeds",
    )
    right.plot(
        x,
        100 * (1 - new.mean(axis=0) / old.mean(axis=0)),
        color=INK,
        lw=2.1,
        label="Reduction in mean MSE",
    )
    for ax, label in zip(
        (left, right),
        ("Mean standardized MSE", "Error reduction without 12Y"),
        strict=True,
    ):
        style(ax)
        ax.set_title(label, loc="left", weight="bold", color=INK, size=14, pad=12)
        ax.set_xticks([1, 10, 20, 30, 40, 50])
        ax.set_xlim(0.4, 50.6)
        ax.set_xlabel("Forecast frame", size=12, color=INK, labelpad=8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    left.set_ylim(bottom=0)
    right.yaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    legend(fig, [*left.lines, right.lines[-1], right.collections[0]], 0.8)
    fig.text(
        0.033,
        0.047,
        "Frame 1 follows the 30 observed frames. Positive reduction means lower error without 12Y. The band spans the three paired reductions.",
        color=MUTED,
        size=11.5,
    )
    save(fig, root / "validation_by_lead.png")


def held_out(root, records):
    """Connect paired seeds and compare means of errors on the same test windows."""
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.5))
    fig.subplots_adjust(
        left=0.116, right=0.888, top=0.67, bottom=0.119, wspace=0.66, hspace=0.58
    )
    header(
        fig,
        "20M Transformer   /   Held-out forecasts",
        "Standardized MSE on the same 71 channels   ·   Validation-selected checkpoints   ·   Lower is better",
    )
    legend(
        fig,
        [
            Line2D([], [], marker="^", color=ORANGE, ls="", ms=9, label="Original 20M"),
            Line2D([], [], marker="o", color=BLUE, ls="", ms=8, label="Without 12Y"),
        ],
        0.795,
    )
    runs = {(r["model"], r["seed"]): r for r in records}
    for col, (split, (title, windows)) in enumerate(TESTS.items()):
        a = axes[0, col].get_position()
        fig.text(
            a.x0,
            0.73,
            f"{title}   ·   {windows:,} windows",
            size=14,
            weight="bold",
            color=INK,
        )
        for ax, key, label in zip(
            axes[:, col], ("mse", "mse50"), ("Frames 1–50", "Frame 50"), strict=True
        ):
            style(ax)
            v = np.array(
                [
                    [runs[k, s][f"{split}_{key}"] for k in ("original", "removed")]
                    for s in SEEDS
                ]
            )
            if (v[:, 0] <= 0).any():
                raise ValueError(f"Non-positive reference error for {split} {key}")
            ax.axhspan(-0.5, 0.5, color=SHADE)
            ax.set_title(label, loc="left", color=INK, size=12.5, weight="bold")
            ax.text(
                1.06, 1.042, "Reduction", color=MUTED, size=11, transform=ax.transAxes
            )
            ax.set_yticks([3, 2, 1, 0], [*(f"Seed {s}" for s in SEEDS), "Mean"])
            ax.set_ylim(-0.5, 3.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.5f}"))
            ax.margins(x=0.07)
            for y, (old, new) in enumerate([v.mean(axis=0), *v[::-1]]):
                ax.plot([old, new], [y, y], lw=2.5, color=MUTED)
                ax.plot(old, y, marker="^", ms=11, color=ORANGE)
                ax.plot(new, y, marker="o", ms=8, color=BLUE, mec="white")
                ax.text(
                    1.06,
                    y,
                    f"{100 * (1 - new / old):+.1f}%",
                    color=INK,
                    size=12,
                    weight="bold" if y == 0 else "normal",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                )
    fig.text(
        0.033,
        0.036,
        "Each line pairs one seed or the means across seeds. Positive reduction means lower error without 12Y. Each panel has its own scale.",
        color=MUTED,
        size=11.5,
    )
    save(fig, root / "transfer.png")


def by_channel(root):
    """Show whether the validation difference extends beyond a few channels."""
    cells = np.full((3, 24), np.nan)
    for row in channel_scores(root):
        cells["XYZ".index(row["axis"]), row["sensor"] - 1] = row["reduction_pct"]
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 6.8))
    fig.subplots_adjust(left=0.07, right=0.968, top=0.749, bottom=0.105, hspace=0.38)
    fig.text(
        0.035,
        0.91,
        "Validation error reduction by sensor and axis",
        weight="bold",
        size=20,
        color=INK,
    )
    fig.text(
        0.035,
        0.848,
        f"Lower error without 12Y on {(cells > 0).sum()} of 71 channels"
        "   ·   Change in mean MSE across three seeds   ·   14,414 windows",
        size=12.5,
        color=MUTED,
    )
    scale = max(np.nanmax(abs(cells)), 1)
    for i, ax in enumerate(axes):
        block = cells[:, i * 12 : (i + 1) * 12]
        ax.imshow(block, aspect="auto", cmap="RdBu", vmin=-scale, vmax=scale)
        ax.xaxis.tick_top()
        ax.set_xticks(range(12), range(1 + 12 * i, 13 + 12 * i))
        ax.set_yticks(range(3), list("XYZ"))
        ax.tick_params(which="both", length=0, labelsize=12, colors=INK, pad=7)
        ax.spines[:].set_visible(False)
        for (y, x), value in np.ndenumerate(block):
            label = f"{value:+.1f}%" if np.isfinite(value) else "Omitted"
            ax.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                size=11.5,
                color="white" if abs(value) > 0.57 * scale else INK,
            )
    fig.text(
        0.035,
        0.032,
        "Blue (+) means lower error without 12Y. Red (−) means higher error. "
        "Columns show sensor numbers. Rows show axes.",
        size=11.5,
        color=MUTED,
    )
    save(fig, root / "validation_by_channel.png")


def main(root, prior):
    if root.resolve() == prior.resolve():
        raise ValueError("Use separate result directories")
    records, _, leads = collect(root, prior)
    curves, picks = load_curves(root, prior)
    comparison(root, curves, picks)
    learning(root, curves, picks)
    validation_by_lead(root, leads)
    by_channel(root)
    held_out(root, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("y12_results"))
    parser.add_argument("--prior", type=Path, default=Path("twenty_results"))
    args = parser.parse_args()
    main(args.root, args.prior)
