"""Freeze issue 5 display windows using only motion in the observed 30 frames."""

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch

from material_axis import CONTEXT, H, COUNTS, FIVE, preflight
from run import check, write

EXAMPLES = Path("video_results/examples.json")
PRIOR = Path("material_axis_results/trajectories.csv")
CONDITIONS = {"positions": "A", "tape": "B"}
TARGETS = {"low": 5, "typical": 50, "high": 95}


def previous_ids(path=PRIOR):
    """Read the four identities only. Ignore signal, forecast and error values."""
    names = {"typical": "typical", "high_change": "high"}
    ids = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if int(r["frame"]) != 0:
                continue
            key = (r["condition"], names[r["example"]])
            check(key not in ids, "duplicate issue 4 window")
            ids[key] = (r["trial"], int(r["start_in_trial"]), int(r["taxel"]))
    check(
        set(ids) == {(c, g) for c in CONDITIONS for g in names.values()}, "issue 4 IDs"
    )
    return ids


@torch.inference_mode()
def motion(data, starts):
    """RMS over 29 × 72 differences. Rank taxels by all three axes together."""
    rms, active = [], []
    for ids in torch.as_tensor(starts, device=data.device).split(256):
        history = data[ids[:, None] + torch.arange(CONTEXT, device=data.device)]
        sq = history.double().diff(dim=1).square()
        rms.append(sq.mean((1, 2)).sqrt().cpu().numpy())
        power = sq.reshape(len(ids), CONTEXT - 1, 24, 3).sum((1, 3))
        active.append(power.argmax(1).cpu().numpy() + 1)
    return np.concatenate(rms), np.concatenate(active)


def select_condition(condition, trials, data, prior):
    """Keep #4 and fill narrow percentile bands with diverse histories.

    Reserve the two previous examples first, including their taxels. Fill high,
    typical and low in that order using new XY. At each step favour the least
    represented object, then least used active taxel, then closest RMS to the
    target percentile, then manifest order and earliest start.
    """
    sizes = np.array([t["n"] - CONTEXT - H + 1 for t in trials])
    check(len(sizes) > 0 and np.all(sizes > 0), "invalid trial length")
    starts = np.concatenate([t["start"] + np.arange(n) for t, n in zip(trials, sizes)])
    owner = np.repeat(np.arange(len(trials)), sizes)
    rms, active = motion(data, starts)
    check(len(rms) == COUNTS[condition][2] and np.isfinite(rms).all(), "window scores")
    ordered = np.sort(rms)
    picks = {g: [] for g in TARGETS}
    counts = Counter()
    used_xy, taxel_counts = set(), Counter()

    def add(i, taxel, group, previous):
        row = trials[owner[i]]
        xy = (row["x"], row["y"])
        check(xy not in used_xy, "duplicate XY")
        used_xy.add(xy)
        taxel_counts[taxel] += 1
        counts[row["object"]] += 1
        picks[group].append(
            dict(
                condition=condition,
                group=group,
                trial=row["id"],
                start=int(starts[i]),
                start_in_trial=int(starts[i] - row["start"]),
                taxel=int(taxel),
                object=row["object"],
                x=row["x"],
                y=row["y"],
                angle=row["angle"],
                history_change_rms=float(rms[i]),
                history_percentile=100
                * float(np.searchsorted(ordered, rms[i]))
                / (len(rms) - 1),
                previous=previous,
            )
        )

    for group in ("typical", "high"):
        trial, offset, taxel = prior[condition, group]
        t = next(j for j, row in enumerate(trials) if row["id"] == trial)
        check(0 <= offset < sizes[t] and 1 <= taxel <= 24, "invalid previous window")
        i = int(sizes[:t].sum() + offset)
        distance = np.abs(rms - np.percentile(rms, TARGETS[group]))
        check(
            np.isclose(distance[i], distance.min(), atol=1e-10, rtol=1e-6),
            "issue 4 history selection mismatch",
        )
        add(i, taxel, group, True)

    for group in ("high", "typical", "low"):
        p = TARGETS[group]
        lo, target, hi = np.percentile(rms, [p - 5, p, p + 5])
        pool = np.flatnonzero((rms >= lo) & (rms <= hi))
        while len(picks[group]) < 4:
            choices = []
            for i in pool:
                row = trials[owner[i]]
                if (row["x"], row["y"]) in used_xy:
                    continue
                choices.append(
                    (
                        counts[row["object"]],
                        taxel_counts[active[i]],
                        abs(rms[i] - target),
                        i,
                    )
                )
            check(choices, f"no eligible {condition} {group} example")
            *_, i = min(choices)
            add(i, active[i], group, False)

    check(
        set(counts) == (FIVE if condition == "positions" else {"woodBarTape"}),
        "objects",
    )
    return [
        dict(id=f"{CONDITIONS[condition]}{j:02d}", **entry)
        for j, entry in enumerate((e for group in TARGETS for e in picks[group]), 1)
    ]


def select(rows, data, prior):
    examples = []
    for condition in CONDITIONS:
        trials = [r for r in rows if r["split"] == condition]
        examples.extend(select_condition(condition, trials, data, prior))
    return examples


def verify(frozen, examples):
    """Require exact IDs and metadata while allowing RMS reduction round-off."""
    check(len(frozen) == len(examples) == 24, "frozen example count")
    for old, new in zip(frozen, examples):
        check(old.keys() == new.keys(), "example fields changed")
        for k in new:
            if k == "history_change_rms":
                check(np.isclose(old[k], new[k], rtol=1e-8, atol=1e-12), "RMS changed")
            else:
                check(old[k] == new[k], "frozen example changed: " + k)


def main():
    rows, _, data, *_ = preflight()
    examples = select(rows, data, previous_ids())
    if EXAMPLES.exists():
        verify(json.loads(EXAMPLES.read_text()), examples)
    else:
        EXAMPLES.parent.mkdir(parents=True, exist_ok=True)
        write(EXAMPLES, examples)
    print(f"Verified {len(examples)} history selections in {EXAMPLES}")


if __name__ == "__main__":
    main()
