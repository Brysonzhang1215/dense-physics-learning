"""Make six T1 + T3 transfer figures from the saved curves, times and examples."""

from collections import defaultdict
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("material_axis_results")
SECTIONS = {
    "positions": "A   ·   New positions",
    "tape": "B   ·   Unseen material",
}
NAMES = {
    "positions": "Five familiar objects at new positions",
    "tape": "Duct tape at familiar positions and angles",
}
OBJECTS = {
    "woodBar": "Bare wood",
    "woodBarPaper": "Baking paper on wood",
    "brush": "Brush",
    "cokeCan": "Coke can",
    "pringlesCan": "Pringles can",
    "woodBarTape": "Duct tape on wood",
}
EXAMPLES = {"typical": "Typical (p50)", "high_change": "High change (p95)"}
INK, MUTED, GRID = "#142C3E", "#4D6277", "#DEE6EE"
MODEL, LAST, TRUTH = "#9E3681", "#6D7787", "#007B66"
FUTURE = 50
LEADS = np.arange(1, FUTURE + 1)
TICKS = [1, *range(5, FUTURE + 1, 5)]


def rows(root, name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))


def curves(records, timings):
    """Require complete leads and leave undefined skill as a visible gap."""
    out = {}
    for key in SECTIONS:
        group = sorted(
            (r for r in records if r["condition"] == key), key=lambda r: int(r["lead"])
        )
        times = sorted(
            (r for r in timings if r["condition"] == key), key=lambda r: int(r["lead"])
        )
        for series in (group, times):
            np.testing.assert_array_equal([int(r["lead"]) for r in series], LEADS)
            np.testing.assert_allclose(
                [float(r["nominal_ms"]) for r in series], LEADS * 10
            )
        ms = np.array([float(r["median_ms"]) for r in times])
        if not np.isfinite(ms).all() or ms[0] <= 0 or np.any(np.diff(ms) <= 0):
            raise ValueError(f"Invalid median lead times for {key}")
        if (
            len({r["windows"] for r in group + times}) != 1
            or int(group[0]["windows"]) <= 0
        ):
            raise ValueError(f"Inconsistent window counts for {key}")
        skill = []
        for r in group:
            zero = float(r["persistence_mse"]) == 0
            if zero != bool(int(r["zero_denominator"])):
                raise ValueError(f"Invalid skill denominator flag for {key}")
            skill.append(np.nan if zero else float(r["skill_pct"]))
        out[key] = {
            "windows": int(group[0]["windows"]),
            "ms": ms,
            "skill": np.asarray(skill),
            "accuracy": np.array([float(r["model_accuracy_pct"]) for r in group]),
            "persistence": np.array(
                [float(r["persistence_accuracy_pct"]) for r in group]
            ),
        }
    return out


def header(fig, section, title, subtitle):
    h = fig.get_figheight()
    for distance, text, size, color, weight in [
        (0.34, SECTIONS[section].upper(), 12, MODEL, "bold"),
        (0.81, title, 22, INK, "bold"),
        (1.16, subtitle, 12, MUTED, "normal"),
    ]:
        fig.text(
            0.044, 1 - distance / h, text, fontsize=size, color=color, weight=weight
        )
    fig.text(
        0.96,
        1 - 0.34 / h,
        f"T1 + T3   30 → {FUTURE}",
        ha="right",
        fontsize=12,
        color=MUTED,
    )


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)


def save(fig, root, name):
    fig.savefig(root / (name + ".png"), dpi=155, facecolor="white")
    plt.close(fig)


def limits(arrays, pct=False, skill=False):
    data = np.concatenate(arrays)
    data = data[np.isfinite(data)]
    if not len(data):
        return -1, 1
    lo, hi = data.min(), data.max()
    span = max(hi - lo, 0.01 if pct else 1e-6)
    if skill:
        return min(-5, lo - 0.09 * span), max(5, hi + 0.09 * span)
    if pct:
        return max(0, lo - 0.115 * span), min(100, hi) + 0.05 * span
    return lo - 0.13 * span, hi + 0.13 * span


def draw_metric(root, section, metric, data):
    acc = metric == "accuracy"
    title = (
        "Tolerance accuracy by forecast lead"
        if acc
        else "Prediction skill by forecast lead"
    )
    note = (
        "Individual readings within ±0.1 training SD per channel   ·   Proxy tolerance"
        if acc
        else "Reduction in mean squared error relative to persistence   ·   Negative values mean higher error"
    )
    keys = ("accuracy", "persistence") if acc else ("skill",)
    bounds = limits([data[c][k] for c in NAMES for k in keys], pct=acc, skill=not acc)
    fig, ax = plt.subplots(figsize=(12.5, 5.95))
    fig.subplots_adjust(left=0.097, right=0.825, top=0.66, bottom=0.14)
    header(fig, section, title, note)
    r = data[section]
    style(ax)
    ax.set_title(
        NAMES[section], loc="left", pad=10, weight="bold", color=INK, fontsize=14
    )
    ax.set_title(
        f"{r['windows']:,} windows   ×   72 channels",
        loc="right",
        pad=10,
        color=MUTED,
        fontsize=11,
    )
    ax.set_xlim(0.55, FUTURE + 0.45)
    ax.set_ylim(bounds)
    ax.set_xticks(TICKS)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    if not acc:
        ax.axhspan(bounds[0], 0, color="#FFF1EC", zorder=-3)
        ax.axhline(0, color=MUTED, lw=1.3)
    ax.text(
        1.035,
        1.04,
        f"FRAME {FUTURE}",
        transform=ax.transAxes,
        fontsize=10.5,
        weight="bold",
        color=MUTED,
    )
    for i, k in enumerate(keys):
        model = i == 0
        color = MODEL if model else LAST
        ls = "-" if model else (0, (4, 2))
        ax.plot(
            LEADS,
            r[k],
            lw=2.5 if model else 2,
            color=color,
            linestyle=ls,
            marker="o" if model else "s",
            ms=5,
            markevery=[t - 1 for t in TICKS],
        )
        v = r[k][-1]
        y = 0.88 - 0.39 * i
        ax.plot(
            [1.035, 1.069],
            [y, y],
            transform=ax.transAxes,
            clip_on=False,
            color=color,
            lw=2.5,
            linestyle=ls,
        )
        ax.text(
            1.08,
            y,
            "T1 + T3" if model else "Persistence",
            transform=ax.transAxes,
            va="center",
            fontsize=11,
            color=color,
        )
        ax.text(
            1.035,
            y - 0.18,
            f"{v:.2f}%" if np.isfinite(v) else "N/A",
            transform=ax.transAxes,
            color=color,
            fontsize=16,
            weight="bold",
        )
    undefined = ~np.isfinite(r["skill"])
    if not acc and not undefined.any():
        # Label extrema so narrow ranges remain readable on the shared scale.
        for name, index, y in (
            ("Peak", r["skill"].argmax(), 0.48),
            ("Low", r["skill"].argmin(), 0.18),
        ):
            ax.text(
                1.035,
                y,
                f"{name} at frame {index + 1}",
                transform=ax.transAxes,
                color=MUTED,
                fontsize=11,
            )
            ax.text(
                1.035,
                y - 0.13,
                f"{r['skill'][index]:.2f}%",
                transform=ax.transAxes,
                color=INK,
                fontsize=12,
                weight="bold",
            )
    if not acc and undefined.any():
        ax.scatter(
            LEADS[undefined],
            np.zeros(undefined.sum()),
            color=INK,
            marker="x",
            zorder=9,
        )
        ax.text(
            1.035,
            0.18,
            "×  Undefined\n    Zero baseline\n    error",
            transform=ax.transAxes,
            color=MUTED,
        )
    ax.set_xlabel(
        f"Forecast lead in frames   ·   10–{10 * FUTURE} ms nominal   ·   Median {r['ms'][0]:.1f} ms at frame 1 and {r['ms'][-1]:.1f} ms at frame {FUTURE}",
        color=MUTED,
        labelpad=11,
        fontsize=11.5,
    )
    save(fig, root, section + "_" + metric)


def trajectories(records):
    groups = defaultdict(list)
    for row in records:
        if row["condition"] in NAMES:
            groups[row["condition"], row["example"]].append(row)
    out = {}
    for key, group in groups.items():
        group.sort(key=lambda r: int(r["frame"]))
        np.testing.assert_array_equal(
            [int(r["frame"]) for r in group], np.arange(-29, FUTURE + 1)
        )
        identity = (
            "object",
            "x",
            "y",
            "angle",
            "trial",
            "taxel",
            "axis",
            "history_change_rms",
        )
        if len({tuple(r[k] for k in identity) for r in group}) != 1:
            raise ValueError(f"Multiple identities for {key}")
        obj = group[0]["object"]
        if obj not in OBJECTS or (obj == "woodBarTape") != (key[0] == "tape"):
            raise ValueError(f"Incorrect object {obj} for {key}")
        y = np.array([float(r["actual"]) for r in group])
        p = np.array([y[29], *[float(r["predicted"]) for r in group[30:]]])
        b = np.array([float(r["persistence"]) for r in group[30:]])
        np.testing.assert_allclose(b, y[29], rtol=1e-5, atol=1e-6)
        if not np.isfinite(y).all() or not np.isfinite(p).all():
            raise ValueError(f"Invalid trajectory for {key}")
        out[key] = group[0], y, p
    return out


def trace(ax, y, p):
    ax.axvspan(0, FUTURE, color="#F0F5FA", zorder=-2)
    ax.axvline(0, ls=":", color=MUTED, lw=1.4)
    ax.plot(range(-29, 1), y[:30], color=INK, lw=2.1)
    ax.plot([0, FUTURE], [y[29]] * 2, color=LAST, ls="--", lw=1.9)
    ax.plot(range(FUTURE + 1), p, color=MODEL, lw=2)
    ax.plot(range(FUTURE + 1), y[29:], color=TRUTH, lw=2)
    ax.set_xlim(-29, FUTURE)


def detail(ax, y, p, bounds):
    """Enlarge a small signal in the unused space above or below the trace."""
    values = np.r_[y, p]
    span = bounds[1] - bounds[0]
    if not 0 < np.ptp(values) < 0.20 * span:
        return
    below = (values.min() - bounds[0]) / span
    above = (bounds[1] - values.max()) / span
    height = min(0.45, max(below, above) - 0.16)
    bottom = 0.10 if below > above else 0.98 - height
    # Keep the two forecast boundaries vertically aligned.
    inset = ax.inset_axes([0.31 * 29 / (29 + FUTURE), bottom, 0.69, height])
    trace(inset, y, p)
    inset.set_ylim(limits([values]))
    inset.set_xticks([-29, 0, FUTURE])
    inset.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
    inset.tick_params(colors=MUTED, labelsize=10, length=0, pad=4)
    for tick in inset.get_xticklabels() + inset.get_yticklabels():
        tick.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.8))
    inset.spines[:].set_color("#A8B8C8")
    inset.text(
        1.12,
        0.5,
        "Detail",
        transform=inset.transAxes,
        color=MUTED,
        fontsize=10,
        weight="bold",
        ha="center",
        va="center",
        rotation=90,
    )


def draw_examples(root, section, data):
    height = 6.85
    fig, axes = plt.subplots(1, 2, figsize=(13.8, height))
    fig.subplots_adjust(
        left=0.093, right=0.97, top=1 - 2.83 / height, bottom=0.97 / height, wspace=0.19
    )
    header(
        fig,
        section,
        "Observed and forecast tactile readings",
        "Examples nearest the 50th and 95th percentiles of RMS frame-to-frame change over the 30 observed frames",
    )
    handles = [
        Line2D(
            [], [], lw=2.3, color=color, ls="--" if color == LAST else "-", label=label
        )
        for color, label in [
            (INK, "Observed"),
            (TRUTH, "True future"),
            (MODEL, "T1 + T3 forecast"),
            (LAST, "Persistence"),
        ]
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=4,
        loc="center left",
        bbox_to_anchor=(0.036, 1 - 1.56 / height),
        labelcolor=INK,
        fontsize=12,
    )
    for j, example in enumerate(EXAMPLES):
        bounds = limits([v for c in NAMES for v in data[c, example][1:]])
        r, y, p = data[section, example]
        ax = axes[j]
        style(ax)
        trace(ax, y, p)
        ax.set_ylim(bounds)
        detail(ax, y, p, bounds)
        ax.set_xticks([-29, *range(-20, FUTURE + 1, 10)])
        ax.yaxis.set_major_locator(MaxNLocator(5))
        trial = " / ".join(r["trial"].strip("/").split("/")[-2:])
        label = OBJECTS[r["object"]]
        ax.text(
            0,
            1.19,
            f"{label}   ·   {EXAMPLES[example]}",
            transform=ax.transAxes,
            fontsize=13.5,
            weight="bold",
            color=INK,
        )
        ax.text(
            0,
            1.06,
            f"({r['x']}, {r['y']})   {r['angle']}°    ·    {trial}    ·    Taxel {r['taxel']} {r['axis']}",
            transform=ax.transAxes,
            fontsize=10.6,
            color=MUTED,
        )
    caption = "Frame relative to last observation   ·   Main scales match by column across tests"
    if any(ax.child_axes for ax in axes):
        caption += "   ·   Insets use local scales"
    fig.supxlabel(
        caption,
        fontsize=11.5,
        color=MUTED,
        y=0.25 / height,
    )
    fig.supylabel(
        "Reading in training SDs",
        fontsize=12,
        color=MUTED,
        x=0.016,
        y=0.5 - 0.68 / height,
    )
    save(fig, root, section + "_trajectories")


def main(root=ROOT):
    leads = curves(rows(root, "leads.csv"), rows(root, "lead_times.csv"))
    examples = trajectories(rows(root, "trajectories.csv"))
    for section in SECTIONS:
        for metric in ("accuracy", "skill"):
            draw_metric(root, section, metric, leads)
        draw_examples(root, section, examples)


if __name__ == "__main__":
    main()
