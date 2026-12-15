"""Compare 30→50 training and a 30+20 open-loop forecast on matched origins."""

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from axis_plots import INK, MUTED, STYLES, save
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RANGES = ("1-30", "31-50")
MODELS = ("shared", "transformer", "t1", "t3", "t13", "t2", "t4", "t5")
LABELS = {"t2": "T2 · taxels", "t4": "T4 · depth", "t5": "T5 · GRU"}
DIRECT, ROLLED = STYLES["transformer"][1], STYLES["t3"][1]


def load_pairs(root):
    """Use the same fitted seeds for each method, excluding legacy reference fits."""
    base = json.loads((root / "diagnostics/persistence.json").read_text())
    if base["windows"] != 17033:
        raise ValueError("Expected 17,033 common validation windows")
    runs = {}
    with (root / "direct_vs_rollout.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            name = row["model"]
            if name == "reference":
                continue
            if name in runs:
                raise ValueError(f"Duplicate result for {name}")
            runs[name] = row
    pairs = {}
    for kind in MODELS:
        seeds = (42,) if kind == "shared" else (42, 43, 44)
        missing = [f"{kind}_{s}" for s in seeds if f"{kind}_{s}" not in runs]
        if missing:
            raise ValueError(f"Missing paired forecasts for {missing}")
        for key in RANGES:
            pairs[kind, key] = tuple(
                mean(float(runs[f"{kind}_{s}"][f"{method}_{key}"]) for s in seeds)
                for method in ("direct", "rolled")
            )
    for key in RANGES:
        pairs["persistence", key] = (base["lead_ranges"][key]["mse"],) * 2
    if not all(
        np.isfinite(a) and a >= 0 and np.isfinite(b) and b > 0
        for a, b in pairs.values()
    ):
        raise ValueError("Invalid MSE in paired forecasts")
    return pairs


def main(root=Path("axis50_results")):
    pairs = load_pairs(root)
    fig = plt.figure(figsize=(16, 7.3))
    fig.text(
        0.035,
        0.922,
        "Direct 50-frame forecasts versus a 30 + 20 rollout",
        weight="bold",
        size=21,
        color=INK,
    )
    fig.text(
        0.035,
        0.866,
        "The rollout feeds the first 30 predictions back into the model for the last 20 frames. Both methods start from the same 30 observations.",
        color=MUTED,
        size=12,
    )
    kinds = (*MODELS, "persistence")
    for column, key in enumerate(RANGES):
        x = 0.133 + column * 0.438
        ax = fig.add_axes([x, 0.19, 0.211, 0.515])
        fig.text(
            x,
            0.785,
            f"Frames {key.replace('-', '–')}",
            color=INK,
            size=15,
            weight="bold",
        )
        ax.set_ylim(len(kinds) - 0.45, -0.55)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="x", color="#DFE6EB", lw=0.9)
        ax.tick_params(length=0, pad=8, colors=MUTED, labelsize=10)
        ax.set_yticks([])
        ax.margins(x=0.075)
        ax.axvline(
            pairs["persistence", key][0], color=STYLES["persistence"][1], ls=":", lw=1.3
        )
        headers = [
            (1.27, "● Direct", DIRECT),
            (1.56, "○ Rollout", ROLLED),
            (1.88, "Gain", MUTED),
        ]
        for offset, label, color in headers:
            ax.text(
                offset,
                1.04,
                label,
                transform=ax.transAxes,
                ha="right",
                color=color,
                weight="bold",
                size=11,
            )
        for i, kind in enumerate(kinds):
            a, b = pairs[kind, key]
            if column == 0:
                ax.text(
                    -0.466,
                    i,
                    LABELS.get(kind, STYLES[kind][0]),
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    color=INK,
                    size=11.2,
                )
            if kind == "persistence":
                ax.scatter(a, i, marker="D", s=48, color=MUTED, zorder=3)
                ax.plot(
                    [0, 1.88],
                    [i - 0.53] * 2,
                    transform=ax.get_yaxis_transform(),
                    color="#CAD5DF",
                    lw=0.8,
                    clip_on=False,
                )
            else:
                ax.plot([a, b], [i, i], color="#A8BBC9", lw=2.6)
                ax.scatter(b, i, s=88, color="white", edgecolor=ROLLED, lw=2, zorder=3)
                ax.scatter(
                    a, i, s=45, color=DIRECT, edgecolor="white", lw=0.8, zorder=4
                )
            gain = 1 - a / b
            values = [
                f"{a:.5f}",
                f"{b:.5f}",
                f"{gain:+.1%}" if kind != "persistence" else "—",
            ]
            shade = (
                STYLES["t1"][1] if gain > 0 else STYLES["t5"][1] if gain < 0 else MUTED
            )
            for (offset, _, _), value in zip(headers, values):
                ax.text(
                    offset,
                    i,
                    value,
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    size=10.8,
                    color=shade if offset == headers[-1][0] else INK,
                )
    fig.text(
        0.035,
        0.073,
        "Mean validation MSE   •   Lower is better. Positive gain means lower error from direct training. Each panel has its own scale.",
        size=11.5,
        color=INK,
    )
    fig.text(
        0.035,
        0.032,
        "17,033 common windows   •   Seeds 42, 43 and 44 for Transformers and their variants   •   Seed 42 for the shared MLP.",
        size=10.5,
        color=MUTED,
    )
    save(fig, root / "horizons.png")


if __name__ == "__main__":
    main()
