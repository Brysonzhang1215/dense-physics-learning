"""Add 20M forecasts to the frozen 1M and 5M panels and 72-window gallery."""

from collections import Counter
from shutil import copyfile

import numpy as np
import torch

import twenty_study
from five_examples import ROLES, TITLES
from five_plots import LABELS, LINES
from five_study import ROOT as PRIOR
from grasp_context import features
from grasp_summary import read, write_csv
from million_examples import readings
from million_plots import legend
from run import batch, check
from video_plots import (
    FRAMES,
    INK,
    MUTED,
    OBJECTS,
    SHADE,
    key,
    read_csv,
    save,
    series,
    style,
)
from video_train import preflight, sha
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

MODELS = dict(**LABELS, twenty="20M")
STYLES = dict(**LINES, twenty=dict(color="#BF5406", marker="^", lw=2.35, ms=5.1))


def inputs():
    """Require unchanged forecasts and window definitions from the 5M run."""
    groups = [(f"{split}_examples.json", f"{split}.csv") for split in ROLES]
    groups.append(("gallery/examples.json", "gallery/trajectories.csv"))
    digests = {
        name: digest
        for digest, name in (
            line.split(maxsplit=1)
            for line in (PRIOR / "artifacts.sha256").read_text().splitlines()
        )
    }
    paths = [name for pair in groups for name in pair] + [
        "gallery/metrics.csv",
        "frozen.json",
    ]
    for name in paths:
        path = PRIOR / name
        check(sha(path) == digests[str(path)], f"changed 5M input {path}")
    return groups


def forecast(net, trials, data, mu, sd, cases):
    """Predict each unique input once, even when it appears in multiple panels."""
    contexts = {}
    for e in cases:
        trial = trials[e["trial"]]
        check(
            trial["split"] == e["condition"]
            and trial["start"] + e["start_in_trial"] == e["start"]
            and 0 <= e["start_in_trial"] <= trial["n"] - 80
            and 1 <= e["taxel"] <= 24
            and all(e[k] == trial[k] for k in ("x", "y", "angle", "object")),
            f"invalid window {e['id']}",
        )
        contexts[e["start"]] = features(trial)
    starts = torch.tensor(list(contexts), device=data.device)
    x, _ = batch(data, starts, 30, 50)
    ctx = torch.tensor(list(contexts.values()), device=data.device, dtype=data.dtype)
    values = (net(x, ctx).double() * sd + mu).cpu().numpy()
    check(
        values.shape == (len(contexts), 50, 72) and np.isfinite(values).all(),
        "bad forecast",
    )
    return dict(zip(contexts, values, strict=True))


def combine(raw, cases, predictions, path):
    """Preserve previous CSV values exactly and verify all 80 measured frames."""
    pred = np.stack([predictions[e["start"]] for e in cases])
    new = readings(raw, cases, {"twenty": pred})
    rows = read_csv(PRIOR / path)
    for row, trace in zip(rows, new, strict=True):
        check(
            all(
                row[k] == str(trace[k])
                for k in ("id", "axis", "frame", "actual", "persistence")
            ),
            f"misaligned {path}",
        )
        check(
            all(bool(row[k]) == (trace["frame"] > 0) for k in LABELS),
            "forecast alignment",
        )
        persistence = row.pop("persistence")
        row.update(twenty=trace["twenty"], persistence=persistence)
    return rows


def draw(path, row, actual, preds):
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.5), sharex=True)
    fig.subplots_adjust(left=0.114, right=0.963, top=0.744, bottom=0.11, hspace=0.2)
    title = f"{row['id']}   /   {TITLES[row['condition']]}   ·   {OBJECTS[row['object']]}   ·   Taxel {row['taxel']}"
    fig.text(0.033, 0.933, title, color=INK, weight="bold", size=20)
    fig.text(0.965, 0.938, "30 → 50   ·   Seed 42", ha="right", color=MUTED, size=12)
    trial = " / ".join(row["trial"].split("/")[-2:])
    fig.text(
        0.033,
        0.878,
        f"XY ({row['x']}, {row['y']})   ·   {row['angle']}°   ·   {trial}   ·   Start {row['start_in_trial']}   ·   "
        f"{row['group'].capitalize()} motion   ·   Percentile {row['history_percentile']:.1f}",
        color=MUTED,
        size=12,
    )
    handles = [
        Line2D([], [], label=v, lw=2, **key(k))
        for k, v in (("history", "Observed"), ("actual", "True future"))
    ]
    handles.extend(
        Line2D([], [], label=f"{v}   {row[k + '_xyz_mse']:.5g}", **STYLES[k])
        for k, v in MODELS.items()
    )
    legend(fig, handles, 0.819, 11.5)
    fig.text(
        0.033,
        0.762,
        "Scores show standardized XYZ MSE over all 50 forecast frames. Lower is better.",
        color=MUTED,
        size=11.5,
    )
    for j, ax in enumerate(axes):
        style(ax)
        ax.axvspan(0, 50, color=SHADE, zorder=-2)
        ax.axvline(0, color=MUTED, ls=(0, (2, 2)), lw=1.1)
        for n, k in enumerate(MODELS):
            ax.plot(
                FRAMES[29:],
                np.r_[actual[29, j], preds[k][:, j]],
                **STYLES[k],
                markevery=(3 + 3 * n, 10),
            )
        ax.plot(FRAMES[:30], actual[:30, j], **key("history"), lw=1.8)
        ax.plot(FRAMES[29:], actual[29:, j], **key("actual"), lw=1.8)
        ax.set_ylabel(
            "XYZ"[j],
            rotation=0,
            labelpad=15,
            va="center",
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
        0.03,
        "Frame 0 ends observation   ·   Shading marks the forecast   ·   Vertical axes show raw sensor counts",
        color=MUTED,
        size=11.5,
        ha="center",
    )
    save(fig, path)


def gallery(root, cases, records, sd):
    prior = read_csv(PRIOR / "gallery/metrics.csv")
    folders = {role: folder for folder, role in ROLES.items()}
    metrics = []
    for i, (case, ref) in enumerate(zip(cases, prior, strict=True)):
        check(
            case["id"] == ref["id"] and ref["seed"] == "42", "wrong gallery reference"
        )
        rows = records[240 * i : 240 * (i + 1)]
        actual = series(rows, "actual").reshape(3, 80).T
        future = [r for r in rows if int(r["frame"]) > 0]
        preds = {k: series(future, k).reshape(3, 50).T for k in MODELS}
        ch = 3 * (case["taxel"] - 1)
        mse = {
            k: float(np.mean(((v - actual[30:]) / sd[ch : ch + 3]) ** 2))
            for k, v in preds.items()
        }
        for k in LABELS:
            np.testing.assert_allclose(mse[k], float(ref[k + "_xyz_mse"]), rtol=1e-12)
        winners = [k for k in MODELS if mse[k] == min(mse.values())]
        row = dict(
            **case,
            seed=42,
            **{k + "_xyz_mse": v for k, v in mse.items()},
            winner=winners[0] if len(winners) == 1 else "tie",
        )
        metrics.append(row)
        folder = root / folders[case["condition"]]
        folder.mkdir(exist_ok=True)
        draw(folder / f"{case['id']}.png", row, actual, preds)
    write_csv(root / "metrics.csv", metrics)
    index(root, metrics)


def index(root, metrics):
    lines = [
        "# 1M, 5M and 20M Transformers · 72 matched forecasts",
        "",
        "[Training](#training) · [Validation](#validation) · [New positions](#new-positions) · [Unseen tape](#unseen-tape)",
        "",
        "Open any ID to see the measured XYZ readings and three seed-42 forecasts. Each model uses its "
        "validation-selected checkpoint. Bold marks the lowest standardized MSE over 50 frames and the "
        "three axes of one taxel. Each axis uses its training standard deviation.",
        "",
        "All windows, positions and sensors match the [earlier gallery](../../five_results/gallery/README.md). "
        "These are individual examples. Their win counts cover only the displayed windows.",
        "",
        "[Window definitions](examples.json) · [Scores](metrics.csv) · [Trajectories](trajectories.csv)",
    ]
    for folder, role in ROLES.items():
        rows = [r for r in metrics if r["condition"] == role]
        wins = Counter(r["winner"] for r in rows)
        counts = " · ".join(f"{v} won **{wins[k]}**" for k, v in MODELS.items())
        if wins["tie"]:
            counts += f" · Tied **{wins['tie']}**"
        lines.extend(
            [
                "",
                f"## {TITLES[role]}",
                "",
                f"{len(rows)} windows · {counts}",
                "",
                "| Window | Object | Motion | Taxel | 1M | 5M | 20M |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for r in rows:
            cells = [
                f"[{r['id']}]({folder}/{r['id']}.png)",
                OBJECTS[r["object"]],
                r["group"],
                str(r["taxel"]),
            ]
            for k in MODELS:
                value = f"{r[k + '_xyz_mse']:.5g}"
                cells.append(f"**{value}**" if k == r["winner"] else value)
            lines.append("| " + " | ".join(cells) + " |")
    (root / "README.md").write_text("\n".join(lines) + "\n")


@torch.inference_mode()
def main():
    groups = inputs()
    rows, meta, data, mu, sd, _, _ = preflight()
    saved, record = twenty_study.lock(meta, mu, sd)
    check(
        record["split"] == read(PRIOR / "frozen.json")["split"] == meta["roles_sha256"],
        "split mismatch",
    )
    net = twenty_study.model(saved["scale", 42], data.device)
    examples = {name: read(PRIOR / name) for name, _ in groups}
    cases = [e for batch in examples.values() for e in batch]
    preds = forecast(net, {r["id"]: r for r in rows}, data, mu, sd, cases)
    raw = np.load("data/raw.npy", mmap_mode="r")
    root = twenty_study.ROOT
    (root / "gallery").mkdir(parents=True, exist_ok=True)
    for name, path in groups:
        group = examples[name]
        full = name == "gallery/examples.json"
        check(len(group) == (72 if full else 3), "missing examples")
        records = combine(raw, group, preds, path)
        copyfile(PRIOR / name, root / name)
        write_csv(root / path, records)
        if full:
            gallery(root / "gallery", group, records, sd.cpu().numpy())
        print(name, len(group), "matched windows")


if __name__ == "__main__":
    main()
