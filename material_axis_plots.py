"""Make the T1 + T3 transfer figures from saved CSVs and learning curves."""

from collections import defaultdict
import json
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("material_axis_results")
SECTIONS = {
    "positions": ("A   ·   New positions", ("wood", "paper")),
    "tape": ("B   ·   Unseen material", ("tape_familiar",)),
    "metal": ("Unseen object/material", ("metal",)),
}
NAMES = {
    "wood": "Bare wood",
    "paper": "Baking paper",
    "tape_familiar": "Duct tape at familiar positions and angles",
    "metal": "Metal bar",
}
EXAMPLES = {"typical": "Typical", "high_change": "High change"}
INK, MUTED, GRID = "#142C3E", "#4D6277", "#DEE6EE"
MODEL, LAST, TRUTH = "#9E3681", "#6D7787", "#007B66"
LEADS = np.arange(1, 31)
TICKS = [1, 5, 10, 15, 20, 25, 30]


def rows(root, name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))


def curves(records, by_xy=False):
    """Require complete leads and leave undefined skill as a visible gap."""
    groups = defaultdict(list)
    for r in records:
        c = r["condition"]
        if c not in NAMES or (by_xy and c not in ("wood", "paper")):
            continue
        key = (c, int(r["x"]), int(r["y"])) if by_xy else c
        groups[key].append(r)
    out = {}
    for key, group in groups.items():
        group.sort(key=lambda r: int(r["lead"]))
        np.testing.assert_array_equal([int(r["lead"]) for r in group], LEADS)
        np.testing.assert_allclose([float(r["nominal_ms"]) for r in group], LEADS * 10)
        if len({r["windows"] for r in group}) != 1 or int(group[0]["windows"]) <= 0:
            raise ValueError(f"Inconsistent window counts for {key}")
        skill = []
        for r in group:
            zero = float(r["persistence_mse"]) == 0
            if zero != bool(int(r["zero_denominator"])):
                raise ValueError(f"Invalid skill denominator flag for {key}")
            skill.append(np.nan if zero else float(r["skill_pct"]))
        out[key] = {
            "windows": int(group[0]["windows"]),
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
        (0.34, SECTIONS[section][0].upper(), 12, MODEL, "bold"),
        (0.81, title, 22, INK, "bold"),
        (1.16, subtitle, 12, MUTED, "normal"),
    ]:
        fig.text(
            0.044, 1 - distance / h, text, fontsize=size, color=color, weight=weight
        )
    fig.text(
        0.96,
        1 - 0.34 / h,
        "T1 + T3    /    30 → 30",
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
    conditions = SECTIONS[section][1]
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
    height = 1.5 + 3.6 * len(conditions) + 0.63
    fig, axes = plt.subplots(len(conditions), 1, squeeze=False, figsize=(12.5, height))
    fig.subplots_adjust(
        left=0.097,
        right=0.825,
        top=1 - 2.03 / height,
        bottom=0.76 / height,
        hspace=0.47,
    )
    header(fig, section, title, note)
    for ax, c in zip(axes[:, 0], conditions):
        r = data[c]
        style(ax)
        ax.set_title(
            NAMES[c], loc="left", pad=10, weight="bold", color=INK, fontsize=14
        )
        ax.set_title(
            f"{r['windows']:,} windows   ×   72 channels",
            loc="right",
            pad=10,
            color=MUTED,
            fontsize=11,
        )
        ax.set_xlim(0.75, 30.3)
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
            "FRAME 30",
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
                markevery=[0, 4, 9, 14, 19, 24, 29],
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
    axes[-1, 0].set_xlabel(
        "Forecast lead in frames   ·   10–300 ms at the nominal 100 Hz rate",
        color=MUTED,
        labelpad=11,
        fontsize=12,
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
            [int(r["frame"]) for r in group], np.arange(-29, 31)
        )
        if (
            len(
                {
                    tuple(r[k] for k in ("x", "y", "angle", "trial", "taxel", "axis"))
                    for r in group
                }
            )
            != 1
        ):
            raise ValueError(f"Multiple identities for {key}")
        y = np.array([float(r["actual"]) for r in group])
        p = np.array([y[29], *[float(r["predicted"]) for r in group[30:]]])
        b = np.array([float(r["persistence"]) for r in group[30:]])
        np.testing.assert_allclose(b, y[29], rtol=1e-5, atol=1e-6)
        if not np.isfinite(y).all() or not np.isfinite(p).all():
            raise ValueError(f"Invalid trajectory for {key}")
        out[key] = group[0], y, p
    return out


def trace(ax, y, p):
    ax.axvspan(0, 30, color="#F0F5FA", zorder=-2)
    ax.axvline(0, ls=":", color=MUTED, lw=1.4)
    ax.plot(range(-29, 1), y[:30], color=INK, lw=2.1)
    ax.plot([0, 30], [y[29]] * 2, color=LAST, ls="--", lw=1.9)
    ax.plot(range(31), p, color=MODEL, lw=2)
    ax.plot(range(31), y[29:], color=TRUTH, lw=2)
    ax.set_xlim(-29, 30)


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
    inset = ax.inset_axes([0.24 * 29 / 59, bottom, 0.76, height])
    trace(inset, y, p)
    inset.set_ylim(limits([values]))
    inset.set_xticks([-29, 0, 30])
    inset.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
    inset.tick_params(colors=MUTED, labelsize=10, length=0, pad=4)
    for tick in inset.get_xticklabels() + inset.get_yticklabels():
        tick.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.8))
    inset.spines[:].set_color("#A8B8C8")
    inset.text(
        1.08,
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
    conditions = SECTIONS[section][1]
    height = 2.1 + 3.74 * len(conditions) + 0.77
    fig, axes = plt.subplots(len(conditions), 2, squeeze=False, figsize=(13.8, height))
    fig.subplots_adjust(
        left=0.093,
        right=0.97,
        top=1 - 2.75 / height,
        bottom=0.82 / height,
        hspace=0.62,
        wspace=0.19,
    )
    header(
        fig,
        section,
        "Observed and forecast tactile readings",
        "Forecast starts after frame 0   ·   Main scales match by column across tests   ·   Insets use local scales",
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
        for i, c in enumerate(conditions):
            r, y, p = data[c, example]
            ax = axes[i, j]
            style(ax)
            trace(ax, y, p)
            ax.set_ylim(bounds)
            detail(ax, y, p, bounds)
            ax.set_xticks([-29, -20, -10, 0, 10, 20, 30])
            ax.yaxis.set_major_locator(MaxNLocator(5))
            trial = " / ".join(r["trial"].strip("/").split("/")[-2:])
            label = "Duct tape at familiar pose" if c == "tape_familiar" else NAMES[c]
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
    fig.supxlabel(
        "Frame relative to last observation", fontsize=12, color=MUTED, y=0.20 / height
    )
    fig.supylabel(
        "Reading in training SDs",
        fontsize=12,
        color=MUTED,
        x=0.016,
        y=0.5 - 0.68 / height,
    )
    save(fig, root, section + "_trajectories")


def draw_xy(root, data):
    pos = sorted({(x, y) for _, x, y in data})
    if len(pos) != 10:
        raise ValueError("Expected the ten held-out XY positions")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.2))
    fig.subplots_adjust(
        left=0.10, right=0.94, top=0.78, bottom=0.13, hspace=0.40, wspace=0.34
    )
    header(
        fig,
        "positions",
        "Forecasts at each held-out position",
        "Each cell is one forecast lead   ·   The last column of numbers gives the value at frame 30",
    )
    for j, k in enumerate(["accuracy", "skill"]):
        vals = np.concatenate([v[k] for v in data.values()])
        if k == "accuracy":
            norm = colors.Normalize(vmin=min(np.floor(vals.min()), 99), vmax=100)
            cmap = plt.get_cmap("viridis").copy()
        else:
            finite = vals[np.isfinite(vals)]
            norm = colors.TwoSlopeNorm(
                vmin=min(-1, np.floor(finite.min(initial=0))),
                vcenter=0,
                vmax=max(1, np.ceil(finite.max(initial=0))),
            )
            cmap = colors.LinearSegmentedColormap.from_list(
                "gain", ["#B53139", "#FFF9F0", "#007766"]
            )
        cmap.set_bad("#B0B8BB")
        for i, c in enumerate(("wood", "paper")):
            ax = axes[i, j]
            arr = np.stack([data[c, x, y][k] for x, y in pos])
            img = ax.imshow(
                arr, aspect="auto", norm=norm, cmap=cmap, interpolation="nearest"
            )
            ax.set_yticks(range(len(pos)), [f"({x}, {y})" for x, y in pos])
            ax.set_xticks(np.array(TICKS) - 1, TICKS)
            ax.set_xticks(np.arange(0.5, 29), minor=True)
            ax.set_yticks(np.arange(0.5, 9), minor=True)
            ax.grid(which="minor", color="white", alpha=0.5, lw=0.65)
            ax.spines[:].set_visible(False)
            ax.tick_params(
                axis="both", which="both", length=0, labelsize=10.5, colors=MUTED, pad=7
            )
            ax.set_title(
                NAMES[c]
                + "   ·   "
                + ("Tolerance accuracy" if k == "accuracy" else "Skill vs persistence"),
                loc="left",
                weight="bold",
                color=INK,
                pad=12,
                fontsize=14,
            )
            for n, value in enumerate(arr[:, -1]):
                ax.text(
                    30,
                    n,
                    f"{value:.1f}%" if np.isfinite(value) else "N/A",
                    fontsize=10.5,
                    color=INK,
                    va="center",
                )
        cb = fig.colorbar(
            img,
            cax=fig.add_axes([0.10 + 0.481 * j, 0.064, 0.357, 0.013]),
            orientation="horizontal",
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=10.5, colors=MUTED)
        cb.set_ticks(norm.inverse(np.linspace(0, 1, 5)))
        cb.ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1 if j else 2))
    fig.text(
        0.044,
        0.84,
        "Forecast lead in frames   /   XY at left   /   Accuracy proxy ±0.1 training SD   /   Negative skill in red   /   Zero baseline error in grey",
        color=MUTED,
        fontsize=11,
    )
    save(fig, root, "positions_by_xy")


def learning(root):
    """Separate the selection and full-pool fits, which use different scalers."""

    def history(name):
        return [
            json.loads(line)
            for line in (root / name / "curve.jsonl").read_text().splitlines()
        ]

    pick, refit = history("selection"), history("refit")
    epoch = min(pick[1:], key=lambda row: row["val"]["mse"])["epoch"]
    if refit[-1]["epoch"] != epoch:
        raise ValueError("Refit duration differs from validation selection")
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5.2), sharey=True, gridspec_kw={"width_ratios": (1.65, 1)}
    )
    fig.subplots_adjust(left=0.091, right=0.972, bottom=0.18, top=0.71, wspace=0.15)
    fig.text(
        0.05,
        0.91,
        "T1 + T3   /   Training on wood and baking paper",
        color=INK,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.05,
        0.84,
        "Full-window MSE in each fit’s training units   ·   Epoch 0 repeats the last reading   ·   Lower is better",
        color=MUTED,
        fontsize=12,
    )
    for ax, rows, title in zip(
        axes,
        (pick, refit),
        (
            "Select duration   ·   33 train / 4 validation positions",
            "Refit   ·   37 training positions",
        ),
    ):
        style(ax)
        ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=13)
        for key, colour, label in (
            ("train", MODEL, "Training"),
            ("val", TRUTH, "Validation"),
        ):
            if key in rows[0]:
                ax.plot(
                    [r["epoch"] for r in rows],
                    [r[key]["mse"] for r in rows],
                    color=colour,
                    lw=2.1,
                    marker="o",
                    markersize=4,
                    label=label,
                )
        # Show only measured epochs, always including the final one.
        ticks = np.linspace(0, len(rows) - 1, min(len(rows), 11)).round().astype(int)
        ax.set_xticks([rows[t]["epoch"] for t in ticks])
        ax.set_xlabel("Epoch", color=MUTED, labelpad=8)
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper right", frameon=False, fontsize=11)
    axes[0].set_ylabel("Mean squared error", color=MUTED, labelpad=8)
    best = pick[epoch]["val"]["mse"]
    axes[0].scatter(epoch, best, color=TRUTH, s=100, edgecolor="white", zorder=4)
    axes[0].annotate(
        f"Epoch {epoch}   ·   {best:.6f}",
        (epoch, best),
        xytext=(0, -21),
        textcoords="offset points",
        ha="center",
        color=TRUTH,
        weight="bold",
    )
    save(fig, root, "learning")


def main(root=ROOT):
    leads = curves(rows(root, "leads.csv"))
    examples = trajectories(rows(root, "trajectories.csv"))
    positions = curves(rows(root, "positions.csv"), by_xy=True)
    for section in SECTIONS:
        for metric in ("accuracy", "skill"):
            draw_metric(root, section, metric, leads)
        draw_examples(root, section, examples)
    draw_xy(root, positions)
    learning(root)


if __name__ == "__main__":
    main()
