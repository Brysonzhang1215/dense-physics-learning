"""Compare seed-42 1M and 5M selections on fixed panels and a 72-window gallery."""

from collections import Counter
from shutil import copyfile

import numpy as np
import torch

import five_study
import million_study
from grasp_context import features
from grasp_export import windows
from grasp_summary import read, write_csv
from million_examples import readings
from million_plots import legend
from run import batch, check, write
from video_examples import motion
from video_plots import (
    FRAMES,
    INK,
    MUTED,
    OBJECTS,
    SHADE,
    key,
    read_csv,
    save,
    style,
)
from video_train import preflight
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

ROLES = dict(training="train", validation="val", positions="positions", tape="tape")
TITLES = dict(
    train="Training", val="Validation", positions="New positions", tape="Unseen tape"
)
TARGETS = dict(low=5, typical=50, high=95)
MODELS = {"one": "1M", "five": "5M"}
STYLES = {
    "one": dict(color="#A11068", marker="s", lw=2.05, ms=4.4, markevery=(3, 10)),
    "five": dict(color="#235BCD", marker="o", lw=2.35, ms=4.8, markevery=(8, 10)),
}


def extend(rows, data, role, prefix, fixed, blocked):
    """Balance pose, object and sensor inside narrow history-only percentile bands."""
    trials = [r for r in rows if r["split"] == role]
    counts = [r["n"] - 79 for r in trials]
    owner = np.repeat(np.arange(len(trials)), counts)
    starts = np.concatenate(
        [r["start"] + np.arange(n) for r, n in zip(trials, counts, strict=True)]
    )
    rms, taxels = motion(data, starts)
    ranks = 100 * np.searchsorted(np.sort(rms), rms) / (len(rms) - 1)
    poses = Counter((e["x"], e["y"]) for e in fixed)
    objects = Counter(e["object"] for e in fixed)
    sensors = Counter(e["taxel"] for e in fixed)
    new = []
    for group, target in TARGETS.items():
        distances = abs(ranks - target)
        candidates = np.flatnonzero(distances <= 2)

        def priority(i):
            trial = trials[owner[i]]
            return (
                poses[trial["x"], trial["y"]],
                objects[trial["object"]],
                sensors[taxels[i]],
                distances[i],
                i,
            )

        for _ in range(3 if role in ("train", "val") else 4):
            eligible = (i for i in candidates if trials[owner[i]]["id"] not in blocked)
            pick = min(eligible, key=priority)
            r = trials[owner[pick]]
            start, taxel = int(starts[pick]), int(taxels[pick])
            new.append(
                dict(
                    id=f"{prefix}{len(fixed) + len(new) + 1:02d}",
                    condition=role,
                    group=group,
                    trial=r["id"],
                    start=start,
                    start_in_trial=start - r["start"],
                    taxel=taxel,
                    object=r["object"],
                    x=r["x"],
                    y=r["y"],
                    angle=r["angle"],
                    history_change_rms=float(rms[pick]),
                    history_percentile=float(ranks[pick]),
                    source="history",
                )
            )
            blocked.add(r["id"])
            poses[r["x"], r["y"]] += 1
            objects[r["object"]] += 1
            sensors[taxel] += 1
    return new


def gallery_cases(rows, data, summaries):
    """Keep A01–12, B01–12, T01–03 and V01–03, then sample 42 other trials."""
    original = windows(rows)
    blocked = {e["trial"] for cases in summaries.values() for e in cases}
    blocked.update(e["trial"] for e in original)
    cases = []
    for (name, role), prefix in zip(ROLES.items(), "TVAB", strict=True):
        fixed = (
            summaries[name]
            if role in ("train", "val")
            else [e for e in original if e["condition"] == role]
        )
        group = [dict(e, source="fixed") for e in fixed]
        group.extend(extend(rows, data, role, prefix, fixed, blocked))
        expected = 4 if role in ("train", "val") else 8
        check(
            Counter(e["group"] for e in group) == {g: expected for g in TARGETS},
            "motion balance",
        )
        for e in group:
            e.pop("previous", None)
        cases.extend(group)
    check(
        len({e["trial"] for e in cases}) == len({e["id"] for e in cases}) == 72,
        "expected 72 distinct trials and IDs",
    )
    return cases


def verify_replay(path, records):
    """Check every original measurement and 1M prediction in raw sensor units."""
    previous = read_csv(path)
    fixed = {r["id"] for r in previous}
    records = [r for r in records if r["id"] in fixed]
    for row, old in zip(records, previous, strict=True):
        for k in ("id", "axis", "frame", "actual", "persistence"):
            check(str(row[k]) == old[k], f"changed {k} in {path}")
    np.testing.assert_allclose(
        [r["one"] for r in records if r["frame"] > 0],
        [float(r["million"]) for r in previous if int(r["frame"]) > 0],
        rtol=0,
        atol=0.1,
        err_msg=f"1M replay failed on {path}",
    )


def draw(path, row, actual, preds):
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.5), sharex=True)
    fig.subplots_adjust(left=0.114, right=0.963, top=0.757, bottom=0.11, hspace=0.20)
    name = f"{row['id']}   /   {TITLES[row['condition']]}   ·   {OBJECTS[row['object']]}   ·   Taxel {row['taxel']}"
    fig.text(0.033, 0.933, name, color=INK, weight="bold", size=20)
    fig.text(0.965, 0.938, "30 → 50   ·   Seed 42", ha="right", color=MUTED, size=12)
    trial = " / ".join(row["trial"].split("/")[-2:])
    fig.text(
        0.033,
        0.881,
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
    legend(fig, handles, 0.82)
    fig.text(
        0.965,
        0.82,
        "Standardized XYZ MSE   ·   Lower is better",
        color=MUTED,
        size=11.5,
        ha="right",
        va="center",
    )
    for j, ax in enumerate(axes):
        style(ax)
        ax.axvspan(0, 50, color=SHADE, zorder=-2)
        ax.axvline(0, color=MUTED, ls=(0, (2, 2)), lw=1.1)
        for k in MODELS:
            ax.plot(
                FRAMES[29:],
                np.r_[actual[29, j], preds[k][:, j]],
                **STYLES[k],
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


def gallery(root, cases, raw, forecasts, sd):
    metrics = []
    lines = [
        "# 1M and 5M Transformers · 72 matched forecasts",
        "",
        "[Training](#training) · [Validation](#validation) · "
        "[New positions](#new-positions) · [Unseen tape](#unseen-tape)",
        "",
        "Open a window to see both seed-42 forecasts against the measured XYZ readings. "
        "MSE averages 150 squared errors across 50 frames and three axes of one taxel. "
        "Each axis uses its training standard deviation. Bold marks the lower error. "
        "These examples illustrate individual forecasts and cover only a subset of the test sets.",
        "",
        "A01–A12 and B01–B12 are the 24 original windows. T01–T03 and V01–V03 retain the "
        "earlier training and validation examples. The additional 42 windows come from "
        "different trials. Motion ranks use only the 30 observations, measured by RMS "
        "change over the 72 standardized channels. Within two percentile points of the "
        "5th, 50th and 95th percentiles for each split, selection favors less represented "
        "XY positions, objects and sensors, then proximity to the target rank. Each new "
        "example shows the sensor with the largest observed XYZ change energy.",
        "",
        "[Window definitions](examples.json) · [Scores](metrics.csv) · "
        "[Trajectories](trajectories.csv)",
    ]
    write(root / "examples.json", cases)
    for folder, role in ROLES.items():
        (root / folder).mkdir(exist_ok=True)
        table = [
            "| Window | Object | Motion | Taxel | 1M | 5M |",
            "|---|---|---|---:|---:|---:|",
        ]
        for i, e in enumerate(cases):
            if e["condition"] != role:
                continue
            start, ch = e["start"], 3 * (e["taxel"] - 1)
            xyz = slice(ch, ch + 3)
            actual = raw[start : start + 80, xyz].astype(float)
            panel = {k: v[i, :, xyz] for k, v in forecasts.items()}
            mse = {
                k: np.mean(((pred - actual[30:]) / sd[xyz]) ** 2)
                for k, pred in panel.items()
            }
            winner = "tie" if mse["one"] == mse["five"] else min(mse, key=mse.get)
            row = dict(
                **e,
                seed=42,
                one_xyz_mse=mse["one"],
                five_xyz_mse=mse["five"],
                winner=winner,
            )
            metrics.append(row)
            path = f"{folder}/{e['id']}.png"
            draw(root / path, row, actual, panel)
            cells = [
                f"[{e['id']}]({path})",
                OBJECTS[e["object"]],
                e["group"],
                str(e["taxel"]),
            ]
            cells.extend(
                f"**{mse[k]:.5g}**" if k == winner else f"{mse[k]:.5g}" for k in MODELS
            )
            table.append("| " + " | ".join(cells) + " |")
        wins = sum(r["condition"] == role and r["winner"] == "five" for r in metrics)
        lines.extend(
            [
                "",
                f"## {TITLES[role]}",
                "",
                f"5M had lower MSE on **{wins} of {len(table) - 2}** windows.",
                "",
                *table,
            ]
        )
    write_csv(root / "metrics.csv", metrics)
    (root / "README.md").write_text("\n".join(lines) + "\n")


@torch.inference_mode()
def main():
    rows, meta, data, mu, sd, _, _ = preflight()
    one, previous = million_study.lock(meta, mu, sd)
    five, current = five_study.lock(meta, mu, sd)
    check(
        (previous["selected_recipe"], current["selected_recipe"])
        == ("control", "scale"),
        "unexpected recipe",
    )
    nets = {
        "one": million_study.model(one["control", 42], data.device),
        "five": five_study.model(five["scale", 42], data.device),
    }
    raw = np.load("data/raw.npy", mmap_mode="r")
    by_id = {r["id"]: r for r in rows}
    prior, root = million_study.ROOT, five_study.ROOT
    (root / "gallery").mkdir(parents=True, exist_ok=True)
    cases_by_split = {name: read(prior / f"{name}_examples.json") for name in ROLES}
    cases_by_split["gallery"] = gallery_cases(rows, data, cases_by_split)
    for name, cases in cases_by_split.items():
        check(
            len(cases) == (72 if name == "gallery" else 3), "unexpected example count"
        )
        for e in cases:
            r = by_id[e["trial"]]
            check(
                r["split"] == e["condition"] == ROLES.get(name, r["split"])
                and all(e[k] == r[k] for k in ("x", "y", "angle", "object"))
                and r["start"] + e["start_in_trial"] == e["start"]
                and 0 <= e["start_in_trial"] <= r["n"] - 80
                and 1 <= e["taxel"] <= 24,
                f"wrong example {e['id']}",
            )
        starts = torch.tensor([e["start"] for e in cases], device=data.device)
        x, _ = batch(data, starts, 30, 50)
        ctx = torch.tensor(
            [features(e) for e in cases], device=data.device, dtype=data.dtype
        )
        forecasts = {
            k: (net(x, ctx).double() * sd + mu).cpu().numpy() for k, net in nets.items()
        }
        for pred in forecasts.values():
            check(
                pred.shape == (len(cases), 50, 72) and np.isfinite(pred).all(),
                "invalid forecast",
            )
        records = list(readings(raw, cases, forecasts))
        path = "gallery/trajectories.csv" if name == "gallery" else f"{name}.csv"
        verify_replay(prior / path, records)
        if name == "gallery":
            verify_replay(prior / "training.csv", records)
            verify_replay(prior / "validation.csv", records)
        write_csv(root / path, records)
        if name == "gallery":
            gallery(root / name, cases, raw, forecasts, sd.cpu().numpy())
        else:
            metadata = f"{name}_examples.json"
            copyfile(prior / metadata, root / metadata)
        print(name, len(cases), "paired forecasts verified")


if __name__ == "__main__":
    main()
