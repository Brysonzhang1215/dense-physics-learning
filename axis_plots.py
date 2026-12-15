"""Plot the seed 42 comparisons from axis_eval.py and the saved epoch logs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


INK = "#142C3E"
MUTED = "#50657A"
STYLES = {
    "actual": ("Actual", INK, "-"),
    "persistence": ("Persistence", "#6F7983", ":"),
    "shared": ("Shared MLP", "#8B5B33", "--"),
    "transformer": ("Transformer", "#335FB6", "-"),
    "reference": ("Original Transformer", "#335FB6", "-"),
    "t1": ("T1 · axes", "#008470", "-"),
    "t3": ("T3 · state", "#DA5806", "-"),
    "t13": ("T1 + T3", "#9E3681", "-"),
    "t2": ("T2", "#7354BD", "-."),
    "t4": ("T4", "#6C8019", "-."),
    "t5": ("T5", "#C02E40", "-."),
}


def load(root, horizon=30):
    diagnostics = root / "diagnostics"
    base = json.loads((diagnostics / "persistence.json").read_text())
    if len(base["lead_mse"]) != horizon or len(base["lead_skill"]) != horizon:
        raise ValueError("Persistence forecast length does not match --horizon")
    selected = {
        key: diagnostics / f"{key}_42.json"
        for key in STYLES
        if (diagnostics / f"{key}_42.json").exists()
    }
    if "transformer" not in selected:
        selected["reference"] = diagnostics / "reference.json"
    scores, curves = {}, {}
    for kind, path in selected.items():
        run = root / path.stem
        if kind == "reference":
            run = root.parent / ("reference" if horizon == 30 else "reference50")
            if not run.exists():
                run = root.parent / f"debug_results/long{horizon}/w24"
        score = json.loads(path.read_text())
        rows = [
            json.loads(line) for line in (run / "curve.jsonl").read_text().splitlines()
        ]
        if (
            score["seed"] != 42
            or score["windows"] != base["windows"]
            or len(score["lead_mse"]) != horizon
            or len(score["lead_skill"]) != horizon
            or any(
                len(e["past"]) != 30
                or len(e["actual"]) != horizon
                or len(e["prediction"]) != horizon
                for e in score["examples"]
            )
            or (kind != "reference" and kind != score["kind"])
            or [r["epoch"] for r in rows] != list(range(len(rows)))
            or np.argmin([r["val"]["mse"] for r in rows]) != score["epoch"]
        ):
            raise ValueError(f"Invalid selection for {path.stem}")
        np.testing.assert_allclose(rows[0]["val"]["mse"], base["mse"], rtol=2e-4)
        np.testing.assert_allclose(
            rows[score["epoch"]]["val"]["mse"], score["mse"], rtol=2e-4
        )
        scores[kind], curves[kind] = score, rows
    return base, scores, curves


def style(kind):
    label, color, pattern = STYLES[kind]
    return dict(label=label, color=color, linestyle=pattern, linewidth=2)


def page(title, subtitle, legend, rows=1):
    # Use the same palette and ordering on all three pages.
    header = 1.82 if len(legend) <= 7 else 2.12
    height = header + (4.3 if rows == 1 else 3.05 * rows) + 0.72
    fig, axes = plt.subplots(rows, 2, figsize=(14, height))
    fig.subplots_adjust(
        left=0.071,
        right=0.978,
        top=1 - header / height,
        bottom=0.65 / height,
        wspace=0.16,
        hspace=0.42,
    )
    fig.text(0.046, 1 - 0.40 / height, title, fontsize=20, weight="bold", color=INK)
    fig.text(0.046, 1 - 0.73 / height, subtitle, fontsize=12, color=MUTED)
    handles = [plt.Line2D([], [], **style(k)) for k in legend]
    fig.legend(
        handles=handles,
        frameon=False,
        loc="upper left",
        ncol=min(7, len(legend)),
        bbox_to_anchor=(0.046, 1 - 0.89 / height),
        borderaxespad=0,
        columnspacing=1.35,
        fontsize=11,
        labelcolor=INK,
    )
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#DFE6EB", linewidth=0.85)
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10.5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6 if rows == 1 else 4))
        ax.margins(x=0.018, y=0.085)
    return fig, axes


def save(fig, path):
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(path)


def learning(root, scores, curves, horizon=30):
    fig, axes = page(
        f"Learning curves for {horizon}-frame forecasts",
        "Seed 42   •   All windows evaluated at fixed weights   •   Rings mark each model’s lowest validation MSE.",
        scores,
    )
    end = max(len(r) for r in curves.values()) - 1
    for ax, split, label in zip(
        axes, ("train", "val"), ("Training", "Inner validation")
    ):
        ax.set_title(f"{label} MSE", loc="left", color=INK, weight="bold", pad=10)
        for kind, rows in curves.items():
            values = [r[split]["mse"] for r in rows]
            ep = scores[kind]["epoch"]
            ax.plot(values, **style(kind), marker=".", markersize=5)
            ax.plot(
                ep,
                values[ep],
                marker="o",
                markersize=7,
                markeredgewidth=2,
                markerfacecolor="white",
                markeredgecolor=STYLES[kind][1],
                zorder=5,
            )
        ax.set_xticks(np.arange(0, end + 1, 5))
        ax.set_xlabel("Epoch", color=MUTED, labelpad=8, fontsize=11)
    save(fig, root / "learning_curves.png")


def leads(root, base, scores, horizon=30):
    all_scores = {"persistence": base, **scores}
    fig, axes = page(
        "Forecast error by lead time"
        if horizon == 30
        else f"Forecast error across {horizon} future frames",
        f"Seed 42   •   {base['windows']:,} inner validation windows   •   Each model uses its selected checkpoint at every lead.",
        all_scores,
    )
    for ax, key, title in zip(
        axes,
        ("lead_mse", "lead_skill"),
        ("Mean squared error", "MSE reduction vs persistence"),
    ):
        ax.set_title(title, loc="left", color=INK, weight="bold", pad=10)
        for kind, result in all_scores.items():
            ax.plot(range(1, horizon + 1), result[key], **style(kind))
        ax.set_xticks([1, *range(5, horizon + 1, 5)])
        ax.set_xlabel("Frames ahead", color=MUTED, labelpad=8, fontsize=11)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    save(fig, root / "lead_scores.png")


def forecasts(root, scores, horizon=30):
    fig, axes = page(
        "Predictions at eight validation positions",
        f"Seed 42   •   Most active history and channel in each position’s first trial   •   The shaded region shows the next {horizon} frames.",
        ["actual", "persistence", *scores],
        rows=4,
    )
    groups = next(iter(scores.values()))["examples"]
    for i, (ax, sample) in enumerate(zip(axes.flat, groups, strict=True)):
        obj, pose = sample["trial"].strip("/").split("/")[:2]
        _, x, y, _ = pose.split("_")
        taxel, axis = divmod(sample["channel"], 3)
        label = f"{obj}   ({x}, {y})     ·     Taxel {taxel + 1}, {'XYZ'[axis]} axis"
        ax.set_title(label, loc="left", color=INK, fontsize=12, weight="bold", pad=9)
        last = sample["past"][-1]
        ax.axvspan(0, horizon, color="#F0F5FA", zorder=-1)
        ax.axvline(0, color="#A7B6C4", linewidth=1)
        ax.plot([0, horizon], [last, last], **style("persistence"))
        for kind, result in scores.items():
            trace = result["examples"][i]
            if any(
                sample[key] != trace[key]
                for key in ("trial", "channel", "start", "past", "actual")
            ):
                raise ValueError(f"Different forecast origins for {kind}")
            ax.plot(
                range(horizon + 1),
                [last, *trace["prediction"]],
                **style(kind),
                alpha=0.95,
            )
        ax.plot(
            range(-29, horizon + 1),
            sample["past"] + sample["actual"],
            **style("actual"),
        )
        ax.set_xticks([-29, *range(-20, horizon + 1, 10)])
    for ax in axes[-1]:
        ax.set_xlabel(
            "Frames from last observation", color=MUTED, labelpad=8, fontsize=11
        )
    fig.supylabel(
        "Standardised reading   ·   Scales vary by panel",
        x=0.007,
        color=MUTED,
        fontsize=11,
    )
    save(fig, root / "forecasts.png")


def repeatability(root, horizon=30):
    """Keep uncertainty across fitted seeds separate from differences by location."""
    by_kind = json.loads((root / "comparison.json").read_text())["across_seeds"]
    if not all(k in by_kind for k in ("t1", "t3", "transformer")):
        return
    rank = [k for k in STYLES if k in by_kind]
    reference = by_kind["transformer"]
    fig, axes = plt.subplots(
        1, 2, figsize=(14, 6.9), gridspec_kw={"width_ratios": [0.82, 1]}
    )
    fig.subplots_adjust(left=0.125, right=0.95, top=0.76, bottom=0.16, wspace=0.67)
    fig.text(
        0.048,
        0.93,
        "What changes across seeds and positions?"
        if horizon == 30
        else f"How do {horizon}-frame forecasts vary across seeds and positions?",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.048,
        0.866,
        "Inner validation   •   Paired seeds   •   Each point or bar uses the checkpoint selected on all eight positions.",
        fontsize=12,
        color=MUTED,
    )
    ax = axes[0]
    for i, k in enumerate(rank):
        x = by_kind[k]["mse"]
        ax.plot([min(x), max(x)], [i, i], color=STYLES[k][1], linewidth=2)
        for j, z in enumerate(x):
            ax.scatter(
                [z],
                [i],
                s=70,
                marker="os^"[j],
                color=STYLES[k][1],
                edgecolor="white",
                linewidth=0.8,
                zorder=4,
                label=f"Seed {42 + j}" if k == "transformer" else None,
            )
    ax.set_yticks(range(len(rank)), [STYLES[k][0] for k in rank])
    ax.invert_yaxis()
    ax.set_xlabel(
        "MSE across all positions   ·   Lower is better", color=MUTED, labelpad=10
    )
    ax.set_title(
        "Selected validation error", loc="left", pad=16, weight="bold", color=INK
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.legend(
        frameon=False,
        ncol=3,
        bbox_to_anchor=(0.5, -0.16),
        loc="upper center",
        columnspacing=0.8,
        handletextpad=0.3,
    )
    ax = axes[1]
    names = list(reference["positions"])
    y = np.arange(len(names))
    keys = [
        k
        for k in ("t1", "t3", "t13")
        if k in rank and by_kind[k]["seeds"] == reference["seeds"]
    ]
    if not keys:
        plt.close(fig)
        return
    height = 0.76 / len(keys)
    for i, k in enumerate(keys):
        gain = [
            1 - by_kind[k]["positions"][p]["mse"] / reference["positions"][p]["mse"]
            for p in names
        ]
        ax.barh(
            y + height * (i - (len(keys) - 1) / 2),
            gain,
            height=0.92 * height,
            color=STYLES[k][1],
            label=STYLES[k][0],
        )
    ax.axvline(0, linewidth=1, color=INK)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_yticks(
        y, [f"{obj}   ({x}, {yy})" for obj, x, yy in (s.split("/") for s in names)]
    )
    ax.invert_yaxis()
    ax.set_title(
        "Change relative to the matched Transformer",
        loc="left",
        pad=16,
        weight="bold",
        color=INK,
    )
    ax.set_xlabel(
        "MSE reduction by position   ·   Positive is better", color=MUTED, labelpad=10
    )
    ax.legend(
        frameon=False, ncol=len(keys), bbox_to_anchor=(0.5, -0.16), loc="upper center"
    )
    for ax in axes:
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#DFE6EB", linewidth=0.8)
        ax.tick_params(length=0, pad=8, colors=MUTED, labelsize=10)
        ax.margins(x=0.09, y=0.08)
    save(fig, root / "repeatability.png")


def main(root=None, horizon=30):
    if horizon not in (30, 50):
        raise ValueError("Expected a forecast of 30 or 50 frames")
    if root is None:
        root = Path("axis_results" if horizon == 30 else "axis50_results")
    base, scores, curves = load(root, horizon)
    if (root / "comparison.json").exists():
        repeatability(root, horizon)
    # Separate follow-up figures keep all model traces legible.
    extra = {"t2", "t4", "t5", "t13"}
    for out, keys in [
        (root, set(scores) - extra),
        (root / "followup", extra | {"transformer", "t1"}),
    ]:
        if out != root and not (extra & set(scores)):
            continue
        out.mkdir(exist_ok=True)
        group = {k: v for k, v in scores.items() if k in keys}
        learning(out, group, {k: curves[k] for k in group}, horizon)
        leads(out, base, group, horizon)
        forecasts(out, group, horizon)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, choices=(30, 50), default=30)
    main(horizon=parser.parse_args().horizon)
