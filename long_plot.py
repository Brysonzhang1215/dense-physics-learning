"""Plot both 30→30 runs, then the selected Transformer's 30 forecast leads."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

ROOT = Path("debug_results/long30")
INK, GRAY, LINE = "#142f49", "#50667b", "#dfe7ef"
TRAIN, VALID, BASE = "#08747b", "#b74b14", "#6b788b"
SPATIAL, METAL = "#1465ae", "#823b93"


def history(width):
    path = ROOT / f"w{width}" / "curve.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if [r["epoch"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"Missing epoch in {path}")
    return np.array([[r["train"]["mse"], r["val"]["mse"]] for r in rows]) * 1000


def leads(folder, split):
    data = json.loads((folder / f"{split}.json").read_text())
    values = np.array(
        [data[k]["normal_mse"]["lead"] for k in ("trained", "persistence")]
    )
    if values.shape != (2, 30) or not np.all(values[1] > 0):
        raise ValueError(
            f"Expected 30 forecast leads and a positive baseline for {split}"
        )
    return 1000 * values


def main():
    curves = {width: history(width) for width in (24, 48)}
    best = {width: int(y[:, 1].argmin()) for width, y in curves.items()}
    winner = min(curves, key=lambda w: curves[w][best[w], 1])
    choice = json.loads((ROOT / "selection.json").read_text())["winner"]
    if (choice["width"], choice["epoch"]) != (winner, best[winner]):
        raise ValueError("Recorded selection differs from validation curves")
    folder = ROOT / f"w{winner}"
    model, baseline = leads(folder, "val")
    np.testing.assert_allclose(model.mean(), curves[winner][best[winner], 1], rtol=1e-4)
    for y in curves.values():
        np.testing.assert_allclose(baseline.mean(), y[0, 1], rtol=1e-4)

    plt.rcParams.update(
        {
            "font.size": 12,
            "text.color": INK,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelcolor": GRAY,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.edgecolor": LINE,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.solid_capstyle": "round",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 9.3), dpi=175)
    fig.subplots_adjust(
        left=0.092, right=0.97, bottom=0.125, top=0.781, wspace=0.25, hspace=0.90
    )
    for ax in axes.flat:
        ax.grid(axis="y", color=LINE, lw=0.85)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(pad=6)
    fig.text(
        0.045,
        0.942,
        "Transformer   /   30 frames in, 30 frames ahead",
        size=21,
        weight="bold",
    )
    fig.text(0.045, 0.894, "Loss by epoch", size=16, weight="bold")
    fig.text(0.045, 0.861, "Normalised MSE × 1,000   ·   Lower is better", color=GRAY)
    limit = max(len(y) - 1 for y in curves.values())
    ymax = max(y.max() for y in curves.values()) * 1.1
    for ax, (width, y) in zip(axes[0], curves.items()):
        epoch = best[width]
        ax.set_title(f"Width {width}", loc="left", pad=12, fontsize=15)
        ax.text(
            1,
            1.08,
            f"Best {y[epoch, 1]:.3f} at epoch {epoch}",
            transform=ax.transAxes,
            color=VALID,
            ha="right",
            weight="bold",
        )
        ax.axhline(
            y[0, 1], color=BASE, ls="--", lw=1.8, label="Last reading (validation)"
        )
        ax.plot(y[:, 0], "o-", color=TRAIN, lw=2, ms=3, label="Training")
        ax.plot(y[:, 1], "o-", color=VALID, lw=2, ms=3.5, label="Validation")
        ax.scatter(epoch, y[epoch, 1], s=110, color=VALID, ec="white", lw=1.5, zorder=4)
        ax.set(xlim=(-0.02 * limit, limit * 1.02), ylim=(0, ymax), xlabel="Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        [handles[i] for i in (1, 2, 0)],
        [labels[i] for i in (1, 2, 0)],
        ncol=3,
        frameon=False,
        loc="center right",
        bbox_to_anchor=(0.985, 0.893),
        handlelength=1.7,
        handletextpad=0.45,
        columnspacing=1.0,
    )

    fig.text(
        0.045,
        0.445,
        f"Forecasts by lead time   /   Width {winner}, epoch {best[winner]}",
        size=16,
        weight="bold",
    )
    x = np.arange(1, 31)
    val, test = axes[1]
    val.set_title("Validation MSE × 1,000", loc="left", pad=37, fontsize=14)
    val.plot(x, model, lw=2.6, color=VALID, label="Transformer")
    val.plot(x, baseline, lw=2.2, color=BASE, ls="--", label="Last reading")
    val.set_ylim(bottom=0)
    test.set_title(
        "Test error reduction vs last reading", loc="left", pad=37, fontsize=14
    )
    for split, label, color, marker in [
        ("A", "Unseen positions", SPATIAL, "o"),
        ("B", "Metal bar", METAL, "s"),
    ]:
        pred, ref = leads(folder, "refit/" + split)
        test.plot(
            x,
            100 * (1 - pred / ref),
            color=color,
            label=label,
            marker=marker,
            markevery=[0, 4, 9, 14, 19, 24, 29],
            ms=5,
            lw=2.3,
        )
    test.axhline(0, color=BASE, lw=1.1, ls="--")
    test.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    for ax in axes[1]:
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.02),
            frameon=False,
            borderaxespad=0,
            borderpad=0.15,
            ncol=2,
            handlelength=1.6,
            columnspacing=1.0,
            handletextpad=0.5,
        )
        ax.set(
            xlim=(0.6, 30.4), xticks=[1, 5, 10, 15, 20, 25, 30], xlabel="Frames ahead"
        )
    fig.text(
        0.045,
        0.025,
        "Epoch 0 repeats the last reading. Losses are unsmoothed. "
        "Positive reductions mean lower test error.",
        size=11,
        color=GRAY,
    )
    fig.savefig(ROOT / "loss.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
