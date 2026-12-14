"""Fresh training on bare and paper-wrapped wood, excluding all other objects."""

import argparse
import hashlib
import json
import time

import numpy as np
import torch

from debug_train import ROOT, MANIFEST, setup, sanity, one_epoch, deadline
from evaluate import threshold, report
from run import (
    load,
    check,
    scale,
    starts,
    evaluate,
    persistence,
    save,
    resume,
    write,
    D,
)

BASE = ROOT / "material"
EPOCHS = 20
KNOWN = {"woodBar": "wood", "woodBarPaper": "paper"}


def position(row):
    return row["x"], row["y"]


def split(rows):
    """Keep all repeats and angles together, including across surface types."""
    poses = {}
    for name in [*KNOWN, "woodBarTape"]:
        poses[name] = {(*position(r), r["angle"]) for r in rows if r["object"] == name}
    check(
        poses["woodBar"] == poses["woodBarPaper"] == poses["woodBarTape"],
        "pose mismatch",
    )
    positions = sorted({(x, y) for x, y, _ in poses["woodBar"]})
    fixed = {position(r) for r in rows if r["object"] in KNOWN and r["split"] == "A"}
    check(len(fixed) == 1 and len(positions) == 47, "unexpected inventory")
    pool = [xy for xy in positions if xy not in fixed]
    held = fixed | {
        pool[i] for i in np.random.default_rng(42).choice(len(pool), 9, replace=False)
    }
    groups = []
    for r in rows:
        obj = r["object"]
        new = position(r) in held
        if obj in KNOWN:
            role = KNOWN[obj] if new else "train"
        elif obj == "woodBarTape":
            role = "tape_new" if new else "tape_familiar"
        elif obj == "metalBar":
            role = "metal"
        else:
            role = "excluded"
        groups.append(dict(r, split=role))
    train = [r for r in groups if r["split"] == "train"]
    check({r["object"] for r in train} == set(KNOWN), "unseen surface in training")
    check(
        {position(r) for r in train} == set(positions) - held,
        "held position in training",
    )
    check(
        not {r["id"] for r in train}
        & {r["id"] for r in groups if r["split"] != "train"},
        "overlap",
    )
    return groups, sorted(held)


def fit(h):
    deadline()
    raw, rows, sha = load()
    check(sha == MANIFEST, "data split changed")
    rows, held = split(rows)
    out = BASE / f"h{h}"
    out.mkdir(parents=True, exist_ok=False)
    a = argparse.Namespace(
        name=f"material/h{h}",
        kind="transformer",
        i=30,
        h=h,
        width=24,
        seed=42,
        lr=0.001,
        epochs=EPOCHS,
        trace=False,
    )
    train = ["train"]
    data, mu, sd = scale(raw, rows, train)
    idx = starts(rows, train, 30, h)
    check(
        len(idx) == sum(r["n"] - 29 - h for r in rows if r["split"] == "train"),
        "window count",
    )
    roles = [(r["id"], r["split"]) for r in rows]
    meta = dict(
        vars(a),
        source_manifest=sha,
        held_xy=held,
        windows=len(idx),
        batch=256,
        device=torch.cuda.get_device_name() if D == "cuda" else "cpu",
        roles_sha256=hashlib.sha256(json.dumps(roles).encode()).hexdigest(),
        counts={
            k: sum(role == k for _, role in roles)
            for k in sorted(set(role for _, role in roles))
        },
    )
    write(out / "config.json", meta)
    sanity(a, data, idx, out, meta, mu, sd)
    net, opt = setup(a)
    torch.manual_seed(a.seed)
    step, start = 0, time.time()
    # No model selection from any test. A fixed 20 passes for both horizons.
    with (out / "train.jsonl").open("x") as log:
        for epoch in range(EPOCHS + 1):
            deadline()
            stats = (
                one_epoch(a, net, opt, data, idx, step, start) if epoch else {"step": 0}
            )
            step = stats["step"]
            net.eval()
            train_score = evaluate(data, idx, 30, h, net)
            stats.update(epoch=epoch, train=train_score)
            print(json.dumps(stats, allow_nan=False), file=log, flush=True)
            print("material", h, epoch, train_score["mse"], flush=True)
            if epoch:
                save(out / "final.pt", net, opt, epoch, step, meta, mu, sd)
    check(
        resume(out / "final.pt", net, opt, meta, mu, sd) == (EPOCHS, step),
        "checkpoint mismatch",
    )
    net.eval()
    with torch.inference_mode():
        cut = threshold(data, idx, 30, h)
        models = {"persistence": lambda x: persistence(x, h), "trained": net}
        for label in ("wood", "paper", "known", "tape_familiar", "tape_new", "metal"):
            target = ["wood", "paper"] if label == "known" else [label]
            ids = starts(rows, target, 30, h)
            check(
                len(ids) > 0
                and not np.intersect1d(idx.cpu().numpy(), ids.cpu().numpy()).size,
                "evaluation overlap",
            )
            report(out, label, rows, data, ids, 30, h, sd, mu, models, cut)
    print("COMPLETE", h, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("horizon", type=int, choices=(30, 50))
    fit(parser.parse_args().horizon)
