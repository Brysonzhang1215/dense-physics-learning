"""Show one high-motion input window per held-out set, selected using only its past."""

import argparse
from pathlib import Path
import numpy as np
from long_plot import plt, INK, GRAY, LINE, TRAIN, VALID, BASE
from long_report import read
from transformer_forecast import LONG_WEIGHTS, FIFTY_WEIGHTS, load_forecaster


def choose(raw, row, sd, horizon):
    # First holdout grasp, 90th percentile of movement in the observed half.
    origins = row["start"] + np.arange(30, row["n"] - horizon + 1)
    history = raw[origins[:, None] - np.arange(30, 0, -1)]
    motion = np.mean((np.diff(history, axis=1) / sd) ** 2, axis=1)
    power = motion.mean(axis=-1)
    i = np.argmin(abs(power - np.quantile(power, 0.9)))
    return origins[i], int(motion[i].argmax())


def main(horizon):
    root = Path("debug_results") / f"long{horizon}"
    path = LONG_WEIGHTS if horizon == 30 else FIFTY_WEIGHTS
    raw, times = [np.load(f"data/{s}.npy", mmap_mode="r") for s in ("raw", "ms")]
    rows = read(Path("results/manifest.json"))
    predict = load_forecaster(path)
    with np.load(path) as weights:
        sd = weights["sd"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), dpi=170)
    fig.subplots_adjust(left=0.084, right=0.98, bottom=0.235, top=0.71, wspace=0.24)
    fig.text(
        0.037,
        0.915,
        f"30 observed frames and {horizon} predicted frames",
        weight="bold",
        color=INK,
        size=18,
    )
    for ax, (split, label) in zip(axes, [("A", "Unseen position"), ("B", "Metal bar")]):
        row = next(r for r in rows if r["split"] == split)
        t, c = choose(raw, row, sd, horizon)
        y = raw[t - 30 : t + horizon, c]
        x = times[t - 30 : t + horizon] - times[t - 1]
        assert len(x) == 30 + horizon and np.all(np.diff(x) > 0)
        pred = predict(raw[t - 30 : t].copy())[:, c]
        actual, forecast = y - y[29], pred - y[29]
        ax.axvspan(0, x[-1], color="#f2f6fb", zorder=-1)
        ax.axhline(0, lw=1.3, ls="--", color=BASE, label="Repeat last reading")
        ax.plot(x[:30], actual[:30], color=INK, lw=2.1, label="Observed")
        ax.plot(x[29:], actual[29:], color=TRAIN, lw=2.4, label="Actual future")
        ax.plot(
            x[29:],
            np.r_[0, forecast],
            color=VALID,
            lw=2,
            ls=(0, (3, 1.5)),
            label="Forecast",
        )
        ax.axvline(0, color=GRAY, lw=0.9, ls=":")
        ax.set_title(
            f"{label}  ·  Taxel {1+c//3}, {'XYZ'[c%3]}",
            color=INK,
            size=13,
            loc="left",
            weight="bold",
        )
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel("Time from last reading (ms)", color=GRAY)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=GRAY, length=0, pad=6)
        ax.grid(axis="y", color=LINE)
        ax.set_axisbelow(True)
        print(row["id"], "forecast start", int(t), "channel", c)
    axes[0].set_ylabel("Change in raw sensor units", color=GRAY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        [handles[i] for i in (1, 2, 3, 0)],
        [labels[i] for i in (1, 2, 3, 0)],
        loc="upper left",
        bbox_to_anchor=(0.03, 0.88),
        ncol=4,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.036,
        0.045,
        "First grasp in each test set. The input motion determines the window and channel. Time uses the measured sensor timestamps.",
        size=10,
        color=GRAY,
    )
    fig.savefig(root / "examples.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", choices=(30, 50), type=int, default=30)
    main(parser.parse_args().horizon)
