"""Compare seed-42 validation selections on matched, history-selected windows."""

import csv

import numpy as np
import torch

import million_study
import width_study
from material_axis import COUNTS
from run import check, starts, write
from transfer_train import read
from video_train import preflight
from width_examples import examples


def verify_examples(name, chosen):
    """Pin the original training and validation windows, including their taxels."""
    prior = read(width_study.ROOT / f"{name}_examples.json")
    for new, old in zip(chosen, prior, strict=True):
        for key in new:
            if key in ("history_change_rms", "history_percentile"):
                np.testing.assert_allclose(new[key], old[key], rtol=1e-6)
            else:
                check(new[key] == old[key], f"{name} example changed at {key}")
    return prior


def readings(raw, chosen, forecasts):
    for i, ex in enumerate(chosen):
        start = ex["start"]
        for j, axis in enumerate("XYZ"):
            channel = 3 * (ex["taxel"] - 1) + j
            actual = raw[start : start + 80, channel].astype(float)
            for frame, value in enumerate(actual, -29):
                row = dict(id=ex["id"], axis=axis, frame=frame, actual=value)
                for key, pred in forecasts.items():
                    row[key] = pred[i, frame - 1, channel] if frame > 0 else ""
                row["persistence"] = actual[29] if frame > 0 else ""
                yield row


def verify_replay(name, records):
    with (width_study.ROOT / f"{name}.csv").open(newline="") as f:
        reference = list(csv.DictReader(f))
    for new, old in zip(records, reference, strict=True):
        for key in ("id", "axis", "frame", "actual", "persistence"):
            check(str(new[key]) == old[key], f"{name} trace changed at {key}")
    for key in ("w48", "w192"):
        np.testing.assert_allclose(
            [r[key] for r in records if r["frame"] > 0],
            [float(r[key]) for r in reference if int(r["frame"]) > 0],
            rtol=0,
            atol=0.1,
        )


@torch.inference_mode()
def main():
    rows, meta, data, mu, sd, train, val = preflight()
    saved, record = million_study.lock(meta, mu, sd)
    recipe = record["selected_recipe"]
    prior, _ = width_study.lock(meta, mu, sd)
    nets = {f"w{w}": width_study.model(prior[w, 42], data.device) for w in (48, 192)}
    nets["million"] = million_study.model(saved[recipe, 42], data.device)
    raw = np.load("data/raw.npy", mmap_mode="r")
    splits = (
        ("train", "training", train),
        ("val", "validation", val),
        ("positions", "positions", starts(rows, ["positions"], 30, 50)),
        ("tape", "tape", starts(rows, ["tape"], 30, 50)),
    )
    seen_trials, seen_ids = set(), set()
    outputs = {}
    for role, name, ids in splits:
        check(len(ids) == COUNTS[role][2], f"unexpected {role} window count")
        chosen, x, ctx = examples(rows, data, ids, role)
        replay = role in ("train", "val")
        if replay:
            chosen = verify_examples(name, chosen)
        if role == "tape":
            # D for duct tape keeps T01–T03 exclusive to the training examples.
            for i, ex in enumerate(chosen, 1):
                ex["id"] = f"D{i:02d}"
        trials = {ex["trial"] for ex in chosen}
        check(seen_trials.isdisjoint(trials), "trial appears in two splits")
        seen_trials.update(trials)
        for i, ex in enumerate(chosen):
            check(ex["id"] not in seen_ids, "duplicate example ID")
            seen_ids.add(ex["id"])
            start = ex["start"]
            np.testing.assert_allclose(
                (x[i].double() * sd + mu).cpu().numpy(),
                raw[start : start + 30],
                atol=0.015,
            )
        forecasts = {
            key: (net(x, ctx).double() * sd + mu).cpu().numpy()
            for key, net in nets.items()
        }
        for pred in forecasts.values():
            check(pred.shape == (3, 50, 72) and np.isfinite(pred).all(), "bad forecast")
        records = list(readings(raw, chosen, forecasts))
        check(len(records) == 720, "incomplete trajectory export")
        if replay:
            verify_replay(name, records)
        outputs[name] = chosen, records

    for name, (chosen, records) in outputs.items():
        write(million_study.ROOT / f"{name}_examples.json", chosen)
        with (million_study.ROOT / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        print(name, recipe, len(records), [ex["id"] for ex in chosen])


if __name__ == "__main__":
    main()
