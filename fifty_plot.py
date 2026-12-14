"""Plot the 30→50 Transformer's unsmoothed losses and forecast quality by lead."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from long_plot import BASE, GRAY, INK, LINE, METAL, SPATIAL, TRAIN, VALID

ROOT = Path("debug_results/long50")
SHADE = "#eaf2fa"


def leads(folder, split):
    report = json.loads((folder / f"{split}.json").read_text())
    values = np.array(
        [report[k]["normal_mse"]["lead"] for k in ("trained", "persistence")]
    )
    if values.shape != (2, 50) or not np.all(values[1] > 0):
        raise ValueError(f"Expected 50 leads and positive baseline errors for {split}")
    return 1000 * values


def main():
    choice = json.loads((ROOT / "selection.json").read_text())["winner"]
    width, epoch = choice["width"], choice["epoch"]
    folder = ROOT / f"w{width}"
    rows = [
        json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()
    ]
    if [r["epoch"] for r in rows] != list(range(len(rows))):
        raise ValueError("Missing epoch in training history")
    y = np.array([[r["train"]["mse"], r["val"]["mse"]] for r in rows]) * 1000
    if epoch != y[:, 1].argmin():
        raise ValueError("Selected epoch differs from validation minimum")
    model, baseline = leads(folder, "val")
    np.testing.assert_allclose(
        [model.mean(), baseline.mean(), choice["mse"] * 1000],
        [y[epoch, 1], y[0, 1], y[epoch, 1]],
        rtol=1e-4,
    )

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
    fig = plt.figure(figsize=(10.7, 9.3), dpi=175)
    grid = fig.add_gridspec(
        2, 2, left=0.092, right=0.97, bottom=0.125, top=0.798, wspace=0.25, hspace=0.84
    )
    loss = fig.add_subplot(grid[0, :])
    val, test = [fig.add_subplot(spec) for spec in (grid[1, 0], grid[1, 1])]
    for ax in (loss, val, test):
        ax.grid(axis="y", color=LINE, lw=0.85)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(pad=6)
    fig.text(
        0.045,
        0.942,
        "Transformer   /   30 frames in, 50 frames ahead",
        size=21,
        weight="bold",
    )
    fig.text(0.045, 0.891, f"Loss by epoch   ·   Width {width}", size=16, weight="bold")
    fig.text(0.045, 0.853, "Normalised MSE × 1,000   ·   Lower is better", color=GRAY)
    fig.text(
        0.97,
        0.852,
        f"Best validation loss {y[epoch, 1]:.3f} at epoch {epoch}",
        color=VALID,
        ha="right",
        weight="bold",
    )
    loss.plot(y[:, 0], "o-", color=TRAIN, lw=2.4, ms=4.6, label="Training")
    loss.plot(y[:, 1], "o-", color=VALID, lw=2.4, ms=4.6, label="Validation")
    loss.axhline(
        y[0, 1],
        color=BASE,
        ls="--",
        lw=1.8,
        label="Last reading (validation)",
        zorder=1.8,
    )
    loss.scatter(epoch, y[epoch, 1], s=130, color=VALID, ec="white", lw=1.7, zorder=4)
    last = len(y) - 1
    loss.set(xlim=(-0.01 * last, last * 1.01), ylim=(0, y.max() * 1.1), xlabel="Epoch")
    step = max(1, (last + 9) // 10)
    ticks = np.arange(0, last - step / 2, step)
    loss.set_xticks([*ticks, last])
    loss.legend(
        loc="center right",
        bbox_to_anchor=(1.015, 1.411),
        ncol=3,
        frameon=False,
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=1.0,
    )

    fig.text(0.045, 0.451, "Forecasts by lead time", size=16, weight="bold")
    fig.text(0.97, 0.452, "Shading marks frames 31–50", color=GRAY, ha="right")
    x = np.arange(1, 51)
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
            markevery=[0, 9, 19, 29, 39, 49],
            ms=5,
            lw=2.3,
        )
    test.axhline(0, color=BASE, lw=1.1, ls="--")
    test.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    for ax in (val, test):
        ax.axvspan(30.5, 50.6, facecolor=SHADE, zorder=0)
        ax.axvline(30.5, color="#b0c7de", lw=1.2, zorder=1)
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
        ax.set(xlim=(0.4, 50.6), xticks=[1, 10, 20, 30, 40, 50], xlabel="Frames ahead")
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
