"""Render the two 30→50 comparisons and their history-selected XYZ galleries."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("video_results")
SECTIONS = {
    "positions": ("A", "New positions", "Five familiar objects at held-out positions"),
    "tape": ("B", "Unseen material", "Duct tape at familiar positions and angles"),
}
OBJECTS = {
    "woodBar": "Bare wood",
    "woodBarPaper": "Baking paper on wood",
    "brush": "Brush",
    "cokeCan": "Coke can",
    "pringlesCan": "Pringles can",
    "woodBarTape": "Duct tape on wood",
}
PREDICTORS = ("video", "t13", "persistence")
INK, MUTED, GRID = "#142C3E", "#4D6277", "#DAE3EB"
SHADE = "#F3F7FB"
COLORS = {
    "history": INK,
    "actual": "#007860",
    "video": "#235BCD",
    "t13": "#A0357D",
    "persistence": "#68768A",
}
LABELS = {
    "history": "Observed",
    "actual": "True future",
    "video": "Joint Transformer",
    "t13": "T1 + T3",
    "persistence": "Persistence",
}
DASH = (0, (4, 2.5))
FRAMES = np.arange(-29, 51)
LEADS = np.arange(1, 51)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def series(rows, col):
    vals = np.array([float(r[col]) for r in rows])
    if not np.isfinite(vals).all():
        raise ValueError(f"Non-finite {col} in input")
    return vals


def read_leads(path):
    """Require matching samples and timestamps. Blank skill means undefined."""
    groups = defaultdict(list)
    for row in read_csv(path):
        groups[row["condition"], row["model"]].append(row)
    data = {}
    for condition in SECTIONS:
        panels = {}
        for name in PREDICTORS:
            rows = sorted(groups[condition, name], key=lambda r: int(r["lead"]))
            np.testing.assert_array_equal(series(rows, "lead"), LEADS)
            accuracy = series(rows, "accuracy_005_pct")
            if (accuracy < 0).any() or (accuracy > 100).any():
                raise ValueError(f"Invalid accuracy for {condition}/{name}")
            panels[name] = dict(
                accuracy=accuracy,
                mse=series(rows, "mse"),
                ms=series(rows, "median_ms"),
                windows=series(rows, "windows"),
                zero=series(rows, "zero_denominator"),
                skill=np.array(
                    [
                        np.nan if not r["skill_pct"] else float(r["skill_pct"])
                        for r in rows
                    ]
                ),
            )
        base = panels["persistence"]
        missing = base["mse"] == 0
        windows = base["windows"][0]
        if windows <= 0 or (np.diff(base["ms"]) <= 0).any():
            raise ValueError("Invalid samples or timing")
        for entry in panels.values():
            np.testing.assert_array_equal(entry["windows"], windows)
            np.testing.assert_allclose(entry["ms"], base["ms"])
            np.testing.assert_array_equal(entry["zero"], missing)
            np.testing.assert_array_equal(~np.isfinite(entry["skill"]), missing)
        data[condition] = panels
    return data


def read_traces(path):
    """Keep the three axes separate. Join curves only at the final observation."""
    groups = defaultdict(list)
    for row in read_csv(path):
        groups[row["id"], row["axis"]].append(row)
    result = {}
    for key, group in groups.items():
        rows = sorted(group, key=lambda r: int(r["frame"]))
        np.testing.assert_array_equal(series(rows, "frame"), FRAMES)
        actual = series(rows, "actual")
        fc = {name: series(rows[30:], name) for name in PREDICTORS}
        np.testing.assert_allclose(fc["persistence"], actual[29], atol=0.01)
        result[key] = {
            "history": actual[:30],
            "actual": actual[29:],
            **{key: np.r_[actual[29], y] for key, y in fc.items()},
        }
    return result


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)


def header(fig, condition, title, subtitle, right, extra=""):
    code, name, _ = SECTIONS[condition]
    for offset, text, color, size, weight in [
        (0.34, f"{code}   /   {name.upper()}{extra}", COLORS["video"], 12, "bold"),
        (0.80, title, INK, 22, "bold"),
        (1.15, subtitle, MUTED, 12, "normal"),
    ]:
        fig.text(
            0.043,
            1 - offset / fig.get_figheight(),
            text,
            color=color,
            fontsize=size,
            weight=weight,
        )
    fig.text(
        0.957,
        1 - 0.34 / fig.get_figheight(),
        right,
        color=MUTED,
        fontsize=12,
        ha="right",
    )


def key(name):
    return dict(
        color=COLORS[name],
        linestyle=DASH if name == "persistence" else "-",
        marker={"t13": "s", "video": "o"}.get(name, ""),
        markersize=4.8,
        markerfacecolor="white" if name == "t13" else COLORS[name],
        markeredgewidth=1.4,
    )


def save(fig, path):
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def paired_limits(data, metric):
    values = np.concatenate(
        [v[metric] for panel in data.values() for v in panel.values()]
    )
    values = values[np.isfinite(values)]
    if not len(values):
        return -1, 1
    low, high = values.min(), values.max()
    span = max(high - low, 0.2)
    if metric == "accuracy":
        return max(0, low - 0.08 * span), min(100.1, high + 0.08 * span)
    return min(-4, low - 0.07 * span), max(4, high + 0.07 * span)


def draw_metric(path, condition, data, metric):
    skill = metric == "skill"
    series_by_model = data[condition]
    base = series_by_model["persistence"]
    bounds = paired_limits(data, metric)
    title = (
        "Prediction skill by forecast lead"
        if skill
        else "Tolerance accuracy by forecast lead"
    )
    subtitle = (
        "Reduction in mean squared error relative to persistence   ·   Negative values mean higher error"
        if skill
        else "Share of individual readings within ±0.05 training SD per channel   ·   Proxy tolerance"
    )
    fig, ax = plt.subplots(figsize=(13.6, 6.6))
    fig.subplots_adjust(left=0.095, right=0.784, top=0.69, bottom=0.155)
    header(
        fig, condition, title, subtitle, "30 → 50    /    Mean over seeds 42, 43, 44"
    )
    style(ax)
    ax.set_title(
        SECTIONS[condition][2],
        loc="left",
        color=INK,
        weight="bold",
        fontsize=14,
        pad=12,
    )
    ax.set_title(
        f"{int(base['windows'][0]):,} windows   ×   72 channels",
        loc="right",
        color=MUTED,
        fontsize=11,
        pad=12,
    )
    ax.set_xlim(0.45, 50.55)
    ax.set_ylim(bounds)
    ax.set_xticks([1, *range(5, 51, 5)])
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    if skill:
        ax.axhspan(bounds[0], 0, color="#FFF2EC", zorder=-3)
        ax.axhline(0, color=GRID, lw=1.2)
    ax.text(
        1.045,
        1.05,
        "FRAME 50",
        transform=ax.transAxes,
        color=MUTED,
        weight="bold",
        fontsize=11,
    )
    for i, name in enumerate(PREDICTORS):
        y = series_by_model[name][metric]
        ax.plot(
            LEADS,
            y,
            **key(name),
            lw=2.2 if i < 2 else 1.9,
            markevery=([0] + list(range(4, 50, 5)))
            if i == 0
            else list(range(2, 50, 5)),
            zorder=4 - i,
        )
        height = 0.91 - 0.326 * i
        ax.plot(
            [1.045, 1.066, 1.087],
            [height] * 3,
            lw=2.2,
            **key(name),
            markevery=[1],
            transform=ax.transAxes,
            clip_on=False,
        )
        ax.text(
            1.103,
            height,
            LABELS[name],
            transform=ax.transAxes,
            color=COLORS[name],
            fontsize=11.5,
            va="center",
        )
        ax.text(
            1.045,
            height - 0.157,
            f"{y[-1]:.2f}%" if np.isfinite(y[-1]) else "Undefined",
            transform=ax.transAxes,
            color=COLORS[name],
            fontsize=17,
            weight="bold",
        )
    note = f"Median time at leads 1 and 50   ·   {base['ms'][0]:.1f} and {base['ms'][-1]:.1f} ms"
    if skill and base["zero"].any():
        z = base["zero"].astype(bool)
        ax.scatter(
            LEADS[z], np.zeros(z.sum()), marker="x", color="#AE4323", s=48, zorder=6
        )
        note = "×  Undefined skill where persistence MSE is zero"
    ax.set_xlabel(
        "Forecast lead in frames     /     " + note,
        labelpad=12,
        color=MUTED,
        fontsize=11.5,
    )
    save(fig, path)


def draw_example(path, example, data):
    trial = " / ".join(example["trial"].split("/")[-2:])
    name = OBJECTS[example["object"]]
    condition = example["condition"]
    if (condition == "tape") != (example["object"] == "woodBarTape"):
        raise ValueError(f"Example assigned to wrong group: {example['id']}")
    fig, axes = plt.subplots(3, 1, figsize=(13.6, 9.6), sharex=True)
    fig.subplots_adjust(left=0.133, right=0.957, top=0.756, bottom=0.106, hspace=0.27)
    header(
        fig,
        condition,
        f"{name}   ·   Taxel {example['taxel']}",
        f"XY ({example['x']}, {example['y']})   ·   {example['angle']}°   ·   Trial {trial}"
        f"   ·   Window start {example['start_in_trial']} (zero-based)",
        "30 → 50    /    Seed 42",
        f"   /   {example['id']}   /   {example['group'].upper()} OBSERVED CHANGE",
    )
    fig.legend(
        handles=[
            Line2D([], [], label=LABELS[k], lw=2.1, **key(k), markevery=[1])
            for k in COLORS
        ],
        loc="center left",
        bbox_to_anchor=(0.043, 0.839),
        borderaxespad=0,
        ncol=5,
        labelcolor=INK,
        frameon=False,
        fontsize=11.8,
        columnspacing=2.2,
    )
    for ax, axis in zip(axes, "XYZ"):
        traces = data[example["id"], axis]
        style(ax)
        ax.axvspan(0, 50, color=SHADE, zorder=-3)
        ax.axvline(0, color=MUTED, lw=1.1, linestyle=(0, (2, 2)), zorder=1)
        for k in ("history", "persistence", "t13", "video", "actual"):
            ax.plot(
                FRAMES[:30] if k == "history" else FRAMES[29:],
                traces[k],
                **key(k),
                lw=1.75 if k in PREDICTORS else 2,
                markevery=(3, 5) if k == "t13" else (5, 5),
            )
        ax.set_xlim(-29, 50)
        ax.set_xticks([-29, -20, -10, 0, 10, 20, 30, 40, 50])
        vals = np.concatenate(list(traces.values()))
        lo, hi = vals.min(), vals.max()
        margin = max((hi - lo) * 0.12, 0.5)
        ax.set_ylim(lo - margin, hi + margin)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(
            StrMethodFormatter("{x:,.0f}" if hi - lo >= 4 else "{x:,.1f}")
        )
        ax.text(
            -0.111,
            0.5,
            axis,
            transform=ax.transAxes,
            ha="left",
            va="center",
            weight="bold",
            fontsize=17,
            color=INK,
        )
    axes[0].text(
        0,
        1.06,
        "Observed   /   30 frames",
        transform=axes[0].transAxes,
        color=INK,
        fontsize=11.5,
        weight="bold",
    )
    axes[0].text(
        0.378,
        1.06,
        "Forecast   /   50 frames",
        transform=axes[0].transAxes,
        color=INK,
        fontsize=11.5,
        weight="bold",
    )
    axes[0].text(
        1,
        1.06,
        "Sensor counts",
        transform=axes[0].transAxes,
        color=MUTED,
        fontsize=11.5,
        ha="right",
    )
    axes[-1].set_xlabel(
        "Frame relative to the last observation   ·   Each axis uses its own vertical scale",
        color=MUTED,
        fontsize=11.5,
        labelpad=12,
    )
    save(fig, path)


def main(root=ROOT):
    root = Path(root)
    leads = read_leads(root / "leads.csv")
    examples = json.loads((root / "examples.json").read_text())
    traces = read_traces(root / "trajectories.csv")
    expected = {
        f"{code}{n:02d}" for code, *_ in SECTIONS.values() for n in range(1, 13)
    }
    if len(examples) != len(expected) or {e["id"] for e in examples} != expected:
        raise ValueError("Expected 12 distinct examples per condition")
    for condition, (prefix, *_) in SECTIONS.items():
        folder = root / condition
        folder.mkdir(exist_ok=True)
        for metric in ("accuracy", "skill"):
            draw_metric(folder / f"{metric}.png", condition, leads, metric)
        for ex in examples:
            if ex["condition"] == condition:
                if not ex["id"].startswith(prefix):
                    raise ValueError(f"Unexpected example: {ex['id']}")
                draw_example(folder / f"{ex['id']}.png", ex, traces)


if __name__ == "__main__":
    main()
