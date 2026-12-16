"""Replay the 20M model without 12Y on the 72 frozen seed-42 examples."""

from collections import Counter, defaultdict
from shutil import copyfile

import numpy as np
import torch

from axis_weights import load_selection
from five_examples import ROLES, TITLES
from grasp_context import features
from grasp_summary import read, write_csv
from million_plots import legend
from run import check
from transfer_channel import Y12
from twenty_study import ROOT as PRIOR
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
from video_train import sha
from width_study import model
from y12_study import ROOT, STUDY
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

KEEP = np.delete(np.arange(72), Y12)
MODELS = {"original": "Original 20M", "removed": "Without 12Y"}
STYLES = {
    "original": dict(color="#BF5406", marker="^", ls=(0, (5, 2)), lw=2.2, ms=5),
    "removed": dict(color="#235BCD", marker="o", lw=2.3, ms=4.7),
}


def inputs():
    """Reuse the original windows, sensors, and full-precision 20M forecasts."""
    digests = {
        name: digest
        for digest, name in (
            line.split(maxsplit=1)
            for line in (PRIOR / "artifacts.sha256").read_text().splitlines()
        )
    }
    gallery = PRIOR / "gallery"
    for path in (
        PRIOR / "frozen.json",
        gallery / "examples.json",
        gallery / "metrics.csv",
        gallery / "trajectories.csv",
    ):
        check(sha(path) == digests[str(path)], f"changed original input {path}")
    cases = read(gallery / "examples.json")
    check(len(cases) == len({c["trial"] for c in cases}) == 72, "gallery trials")
    scores = read_csv(gallery / "metrics.csv")
    traces = defaultdict(list)
    for row in read_csv(gallery / "trajectories.csv"):
        traces[row["id"]].append(row)
    return cases, scores, traces


@torch.inference_mode()
def forecast(cases, root):
    """Only pass the retained 71 channels of the 30 observations to the model."""
    rows, meta, data, mu, sd, _, _ = STUDY.prepare()
    record = read(root / "frozen.json")
    selected = record["runs"]["scale_42"]
    path = root / "scale_42/selected.npz"
    check(sha(path) == selected["sha256"], "changed checkpoint")
    ck = load_selection(path)
    cfg = ck["config"]
    check(
        cfg["roles_sha256"]
        == record["split"]
        == meta["roles_sha256"]
        == read(PRIOR / "frozen.json")["split"]
        and (cfg["seed"], cfg["params"], cfg["i"], cfg["h"])
        == (42, STUDY.params, 30, 50)
        and cfg["experiment"] == "scale_42"
        and cfg["recipe"] == STUDY.recipes["scale"]
        and record["selected_recipe"] == "scale"
        and ck["epoch"] == selected["step"],
        "unexpected selection",
    )
    mu, sd = mu.cpu(), sd.cpu()
    torch.testing.assert_close(ck["mean"], mu)
    torch.testing.assert_close(ck["sd"], sd)
    trials = {row["id"]: row for row in rows}
    contexts = []
    for e in cases:
        trial = trials[e["trial"]]
        check(
            e["condition"] == trial["split"]
            and e["start"] == trial["start"] + e["start_in_trial"]
            and 0 <= e["start_in_trial"] <= trial["n"] - 80
            and all(e[k] == trial[k] for k in ("x", "y", "angle", "object")),
            f"invalid window {e['id']}",
        )
        contexts.append(features(trial))
    starts = torch.tensor([e["start"] for e in cases], device=data.device)
    x = data[starts[:, None] + torch.arange(30, device=data.device)].cpu()
    net = model(ck, "cpu")
    pred = net(x, torch.tensor(contexts, dtype=x.dtype)).double()
    check(pred.shape == (len(cases), 50, 71) and torch.isfinite(pred).all(), "forecast")
    return (pred * sd + mu).numpy(), sd.numpy()


def compare(case, ref, rows, pred, sd, raw):
    """Compare on the same retained axes, including X and Z at sensor 12."""
    check(ref["id"] == case["id"] and ref["seed"] == "42", "unmatched reference")
    cols = np.flatnonzero(KEEP // 3 == case["taxel"] - 1)
    axes = "".join("XYZ"[c % 3] for c in KEEP[cols])
    check(axes == ("XZ" if case["taxel"] == 12 else "XYZ"), "sensor mapping")
    rows = [r for r in rows if r["axis"] in axes]
    actual = series(rows, "actual").reshape(len(axes), 80).T
    start = case["start"]
    np.testing.assert_array_equal(actual, raw[start : start + 80, KEEP[cols]])
    future = [r for r in rows if int(r["frame"]) > 0]
    preds = {
        "original": series(future, "twenty").reshape(len(axes), 50).T,
        "removed": pred[:, cols],
    }
    traces = []
    for j, axis in enumerate(axes):
        block = rows[j * 80 : (j + 1) * 80]
        np.testing.assert_array_equal(series(block, "frame"), FRAMES)
        for r in block:
            frame = int(r["frame"])
            check(r["axis"] == axis and bool(r["twenty"]) == (frame > 0), "alignment")
            traces.append(
                dict(
                    id=case["id"],
                    axis=axis,
                    frame=frame,
                    actual=r["actual"],
                    original=r["twenty"],
                    removed=preds["removed"][frame - 1, j] if frame > 0 else "",
                )
            )
    mse = {
        k: float(np.mean(((v - actual[30:]) / sd[cols]) ** 2)) for k, v in preds.items()
    }
    if axes == "XYZ":
        np.testing.assert_allclose(
            mse["original"], float(ref["twenty_xyz_mse"]), rtol=1e-12
        )
    winners = [k for k in MODELS if mse[k] == min(mse.values())]
    result = dict(
        **case,
        seed=42,
        axes=axes,
        original_mse=mse["original"],
        removed_mse=mse["removed"],
        winner=winners[0] if len(winners) == 1 else "tie",
    )
    return result, traces, actual, preds


def draw(path, row, actual, preds):
    height = 3 + 1.9 * len(row["axes"])
    fig, axes = plt.subplots(len(row["axes"]), 1, figsize=(13, height), sharex=True)
    fig.subplots_adjust(
        left=0.114, right=0.963, top=1 - 2.30 / height, bottom=0.94 / height, hspace=0.2
    )
    title = f"{row['id']}   /   {TITLES[row['condition']]}   ·   {OBJECTS[row['object']]}   ·   Sensor {row['taxel']}"
    fig.text(0.033, 1 - 0.56 / height, title, color=INK, weight="bold", size=20)
    fig.text(
        0.965,
        1 - 0.52 / height,
        "30 → 50   ·   Seed 42",
        ha="right",
        color=MUTED,
        size=12,
    )
    trial = " / ".join(row["trial"].split("/")[-2:])
    fig.text(
        0.033,
        1 - 1.02 / height,
        f"XY ({row['x']}, {row['y']})   ·   {row['angle']}°   ·   {trial}   ·   Start {row['start_in_trial']}   ·   "
        f"{row['group'].capitalize()} input motion   ·   Percentile {row['history_percentile']:.1f}",
        color=MUTED,
        size=12,
    )
    handles = [
        Line2D([], [], label=v, lw=2, **key(k))
        for k, v in (("history", "Observed"), ("actual", "True future"))
    ]
    handles.extend(
        Line2D([], [], label=f"{v}   {row[k + '_mse']:.5g}", **STYLES[k])
        for k, v in MODELS.items()
    )
    legend(fig, handles, 1 - 1.51 / height, 11.5)
    fig.text(
        0.033,
        1 - 2.01 / height,
        f"Scores show standardized MSE over {row['axes']} and all 50 forecast frames. Lower is better.",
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
                markevery=(3 + 4 * n, 10),
            )
        ax.plot(FRAMES[:30], actual[:30, j], **key("history"), lw=1.8)
        ax.plot(FRAMES[29:], actual[29:, j], **key("actual"), lw=1.8)
        ax.set_ylabel(
            row["axes"][j],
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
        0.25 / height,
        "Frame 0 ends observation   ·   Shading marks the forecast   ·   Vertical axes show raw sensor counts",
        color=MUTED,
        size=11.5,
        ha="center",
    )
    save(fig, path)


def index(root, metrics):
    lines = [
        "# 20M Transformers with and without sensor 12 Y",
        "",
        "[Training](#training) · [Validation](#validation) · [New positions](#new-positions) · [Unseen tape](#unseen-tape)",
        "",
        "Each graph compares both validation-selected seed 42 models on one sensor. "
        "The original model uses all 72 inputs. The retrained model uses 71. "
        "Both scores cover all 50 forecast frames on the same axes, using each channel’s training standard deviation. "
        "At sensor 12 only X and Z count. Bold marks the lower mean squared error.",
        "",
        "The 72 windows, sensors and input motion labels are fixed from the "
        "[original gallery](../../twenty_results/gallery/README.md). "
        "Win counts describe these examples only.",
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
                "| Window | Object | Motion | Sensor | Axes | Original 20M | Without 12Y |",
                "|---|---|---|---:|---|---:|---:|",
            ]
        )
        for r in rows:
            cells = [
                f"[{r['id']}]({folder}/{r['id']}.png)",
                OBJECTS[r["object"]],
                r["group"],
                str(r["taxel"]),
                r["axes"],
            ]
            for k in MODELS:
                value = f"{r[k + '_mse']:.5g}"
                cells.append(f"**{value}**" if k == r["winner"] else value)
            lines.append("| " + " | ".join(cells) + " |")
    (root / "README.md").write_text("\n".join(lines) + "\n")


def main():
    cases, scores, old = inputs()
    forecasts, sd = forecast(cases, ROOT)
    raw = np.load("data/raw.npy", mmap_mode="r")
    root = ROOT / "gallery"
    folders = {role: root / folder for folder, role in ROLES.items()}
    for path in folders.values():
        path.mkdir(parents=True, exist_ok=True)
    metrics, records = [], []
    for case, ref, pred in zip(cases, scores, forecasts, strict=True):
        row, traces, actual, preds = compare(case, ref, old[case["id"]], pred, sd, raw)
        metrics.append(row)
        records.extend(traces)
        draw(folders[row["condition"]] / f"{row['id']}.png", row, actual, preds)
    copyfile(PRIOR / "gallery/examples.json", root / "examples.json")
    write_csv(root / "metrics.csv", metrics)
    write_csv(root / "trajectories.csv", records)
    index(root, metrics)
    print(len(metrics), "matched windows,", len(records), "retained readings")


if __name__ == "__main__":
    main()
