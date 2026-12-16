"""Replay all 24 original gallery windows with three seed-42 checkpoints."""

import numpy as np
import torch

import million_study
import width_study
from grasp_context import features
from grasp_export import windows
from grasp_summary import write_csv
from million_examples import readings
from million_plots import MODELS, label, legend
from run import batch, check
from video_plots import (
    FRAMES,
    INK,
    MUTED,
    OBJECTS,
    SECTIONS,
    SHADE,
    key,
    save,
    style,
)
from video_train import preflight, restore
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

NAMES = {"million": "1M", "w48": "Width 48", "t13": "T1 + T3"}
STYLES = {
    "t13": dict(color="#AB5013", marker="^", lw=1.75),
    "w48": MODELS["w48"],
    "million": MODELS["million"],
}


def compare(example, actual, forecasts, sd, recipe):
    """Average squared standardized errors over leads 1–50 and this taxel's XYZ."""
    errors = {
        name: float(np.mean(((pred - actual[30:]) / sd) ** 2))
        for name, pred in forecasts.items()
    }

    def winner(*names):
        best = min(errors[k] for k in names)
        winners = [k for k in names if errors[k] == best]
        return winners[0] if len(winners) == 1 else "tie"

    return dict(
        **example,
        seed=42,
        recipe=recipe,
        **{f"{k}_xyz_mse": errors[k] for k in NAMES},
        winner_vs_w48=winner("million", "w48"),
        winner_vs_t13=winner("million", "t13"),
        winner=winner(*NAMES),
    )


def draw(path, row, actual, predictions):
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.7), sharex=True)
    fig.subplots_adjust(left=0.111, right=0.966, top=0.739, bottom=0.105, hspace=0.17)
    title = f"{row['id']}   /   {SECTIONS[row['condition']][1]}   ·   {OBJECTS[row['object']]}   ·   Taxel {row['taxel']}"
    fig.text(0.033, 0.934, title, color=INK, weight="bold", size=20)
    fig.text(
        0.967,
        0.938,
        f"{label(row['recipe'])}   ·   Seed 42",
        ha="right",
        size=12,
        color=MUTED,
    )
    trial = " / ".join(row["trial"].split("/")[-2:])
    fig.text(
        0.033,
        0.885,
        f"XY ({row['x']}, {row['y']})   ·   {row['angle']}°   ·   {trial}   ·   Start {row['start_in_trial']}   ·   "
        f"{row['group'].capitalize()} motion   ·   30 observed, 50 forecast",
        size=12,
        color=MUTED,
    )
    handles = [
        Line2D([], [], label=name, lw=2, **key(k))
        for k, name in (("history", "Observed"), ("actual", "True future"))
    ]
    for k in STYLES:
        handles.append(
            Line2D(
                [],
                [],
                label=f"{NAMES[k]}   {row[k + '_xyz_mse']:.4g}",
                **STYLES[k],
                ms=5,
            )
        )
    legend(fig, handles, 0.83)
    fig.text(
        0.033,
        0.773,
        "Model scores show standardized XYZ MSE over the 50 forecast frames. Lower is better.",
        color=MUTED,
        size=11.5,
    )
    for j, ax in enumerate(axes):
        style(ax)
        ax.axvspan(0, 50, color=SHADE, zorder=-2)
        ax.axvline(0, color=MUTED, ls=(0, (2, 2)), lw=1.1)
        ax.plot(FRAMES[:30], actual[:30, j], **key("history"), lw=1.8)
        for n, k in enumerate(STYLES):
            ax.plot(
                FRAMES[29:],
                np.r_[actual[29, j], predictions[k][:, j]],
                **STYLES[k],
                markevery=(2 + n * 2, 7),
                ms=4.5,
            )
        ax.plot(FRAMES[29:], actual[29:, j], **key("actual"), lw=1.9)
        ax.set_ylabel(
            "XYZ"[j],
            va="center",
            labelpad=15,
            rotation=0,
            color=INK,
            size=16,
            weight="bold",
        )
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[-1].set_xlim(-29, 50)
    axes[-1].set_xticks([-29, -20, -10, 0, 10, 20, 30, 40, 50])
    fig.text(
        0.53,
        0.026,
        "Frame 0 ends observation   ·   Shading marks the forecast   ·   Vertical axes show raw sensor counts",
        ha="center",
        color=MUTED,
        size=11.5,
    )
    save(fig, path)


def index(root, records, recipe):
    lines = [
        "# All 24 fixed windows · 30→50",
        "",
        f"Each chart compares {label(recipe)}, width 48 and T1 + T3 for seed 42. "
        "Click a window ID to see the original XYZ readings and all three forecasts.",
        "",
        "Scores average 150 squared errors per window across 50 frames and the displayed "
        "taxel’s three axes, each scaled by its training standard deviation. Bold marks "
        "the lowest MSE. These examples illustrate individual forecasts. They do not "
        "estimate performance over the full test sets.",
        "",
        "[Fixed windows](../../video_results/examples.json) · [Scores](metrics.csv) · "
        "[Raw trajectories](trajectories.csv)",
    ]
    for role, (_, title, _) in SECTIONS.items():
        rows = [r for r in records if r["condition"] == role]
        lines.extend(["", f"## {title}", ""])
        wins = [
            sum(r[f"winner_vs_{k}"] == "million" for r in rows) for k in ("w48", "t13")
        ]
        lines.extend(
            [
                f"1M beat width 48 on **{wins[0]} of 12** windows and T1 + T3 on **{wins[1]} of 12**.",
                "",
                "| Window | Surface or object | Motion | Taxel | 1M | Width 48 | T1 + T3 |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for r in rows:
            cells = [
                f"[{r['id']}]({role}/{r['id']}.png)",
                OBJECTS[r["object"]],
                r["group"],
                str(r["taxel"]),
            ]
            for k in NAMES:
                value = f"{r[k + '_xyz_mse']:.5g}"
                cells.append(f"**{value}**" if r["winner"] == k else value)
            lines.append("| " + " | ".join(cells) + " |")
    (root / "README.md").write_text("\n".join(lines) + "\n")


@torch.inference_mode()
def main():
    rows, meta, data, mu, sd, _, val = preflight()
    saved, record = million_study.lock(meta, mu, sd)
    recipe = record["selected_recipe"]
    prior, _ = width_study.lock(meta, mu, sd)
    cases = windows(rows)
    t13, _ = restore("t13_42", meta, data, mu, sd, val)
    x, _ = batch(
        data, torch.tensor([e["start"] for e in cases], device=data.device), 30, 50
    )
    ctx = torch.tensor(
        [features(e) for e in cases], device=data.device, dtype=data.dtype
    )
    preds = {
        "million": million_study.model(saved[recipe, 42], data.device)(x, ctx),
        "w48": width_study.model(prior[48, 42], data.device)(x, ctx),
        "t13": t13(x),
    }
    forecasts = {k: (v.double() * sd + mu).cpu().numpy() for k, v in preds.items()}
    for pred in forecasts.values():
        check(
            pred.shape == (24, 50, 72) and np.isfinite(pred).all(), "invalid forecast"
        )
    root = million_study.ROOT / "gallery"
    for role in SECTIONS:
        (root / role).mkdir(parents=True, exist_ok=True)
    raw = np.load("data/raw.npy", mmap_mode="r")
    records = []
    for i, e in enumerate(cases):
        start, channel = e["start"], 3 * (e["taxel"] - 1)
        xyz = slice(channel, channel + 3)
        actual = raw[start : start + 80, xyz].astype(float)
        np.testing.assert_allclose(
            (x[i].double() * sd + mu).cpu().numpy()[:, xyz], actual[:30], atol=0.015
        )
        panel = {k: v[i, :, xyz] for k, v in forecasts.items()}
        row = compare(e, actual, panel, sd[xyz].cpu().numpy(), recipe)
        records.append(row)
        draw(root / e["condition"] / f"{e['id']}.png", row, actual, panel)
    write_csv(root / "metrics.csv", records)
    write_csv(root / "trajectories.csv", list(readings(raw, cases, forecasts)))
    index(root, records, recipe)
    print("Saved", len(records), "fixed seed-42 plots to", root)


if __name__ == "__main__":
    main()
