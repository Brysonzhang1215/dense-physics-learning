"""Revised #4. One 30→50 T1 + T3 fit for grouped positions and unseen tape."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import debug_train as trainer
from axis_train import args_for
from axis_weights import load_selection
from debug_models import build
from material import position, split
from run import check, D, evaluate, load, scale, starts, write

OUT = Path("material_axis_results")
FROZEN = "26259ab997df5aa6021551cd43ec71a290f803c9ef6c32cfdb2fb2eb1e2fe043"
TIME_SHA = "b7fa371264c989cf0567a75eb659c4b6505442de1b6595490fd94297fd082011"
WOOD = {"woodBar", "woodBarPaper"}
FIVE = WOOD | {"cokeCan", "pringlesCan", "brush"}
SEED, EPOCHS, PATIENCE = 42, 30, 10
CONTEXT, H, PARAMS = 30, 50, 16356
COUNTS = {
    "train": (2435, 510668, 318303),
    "val": (110, 23104, 14414),
    "positions": (340, 71106, 44246),
    "tape": (390, 81637, 50827),
    "exclude_tape": (140, 29351, 18291),
    "exclude_metal": (340, 71082, 44222),
}


def digest(rows):
    return hashlib.sha256(
        json.dumps([(r["id"], r["split"]) for r in rows]).encode()
    ).hexdigest()


def group(row):
    # Wood and paper share bar coordinates. Brush and cans have separate frames.
    name = row["object"]
    return ("wood" if name in WOOD else name, *position(row))


def pose(r):
    return (*position(r), r["angle"])


def partition(source):
    original, held = split(source)
    check(digest(original) == FROZEN, "frozen wood locations changed")
    trained = {
        name: {
            pose(r)
            for r in source
            if r["object"] == name and r["split"] == "train" and position(r) not in held
        }
        for name in WOOD
    }
    check(trained["woodBar"] == trained["woodBarPaper"], "wood pose mismatch")
    rows = []
    for r in source:
        name = r["object"]
        if name == "woodBarTape":
            role = "tape" if pose(r) in trained["woodBar"] else "exclude_tape"
        elif name == "metalBar":
            role = "exclude_metal"
        else:
            check(name in FIVE, "unknown object")
            new = r["split"] == "A" or (name in WOOD and position(r) in held)
            role = "positions" if new else r["split"]
            check(role in ("train", "val", "positions"), "unknown role")
        rows.append(dict(r, split=role))
    check(len(rows) == len({r["id"] for r in rows}), "duplicate trials")
    counts, seen, groups = {}, set(), {}
    for role, expected in COUNTS.items():
        seq = [r for r in rows if r["split"] == role]
        n = sum(r["n"] for r in seq)
        windows = sum(max(0, r["n"] - CONTEXT - H + 1) for r in seq)
        check((len(seq), n, windows) == expected, "coverage " + role)
        by_object = Counter(r["object"] for r in seq)
        coords = {group(r) for r in seq}
        counts[role] = dict(
            trials=len(seq),
            frames=n,
            windows=windows,
            xy_groups=len(coords),
            by_object=dict(by_object),
        )
        if role in ("train", "val", "positions"):
            check(
                set(by_object) == FIVE and seen.isdisjoint(coords), "position leakage"
            )
            seen.update(coords)
            if role != "train":
                groups[role] = sorted(coords)
        elif role == "tape":
            check({pose(r) for r in seq} == trained["woodBar"], "tape pose mismatch")
    for obj in WOOD:
        check(
            {
                position(r)
                for r in rows
                if r["object"] == obj and r["split"] == "positions"
            }
            == set(held),
            "wood holdout",
        )
    meta = dict(
        source_manifest=trainer.MANIFEST,
        wood_split_sha256=FROZEN,
        roles_sha256=digest(rows),
        counts=counts,
        held_xy=groups["positions"],
        validation_xy=groups["val"],
        seed=SEED,
        kind="t13",
        params=PARAMS,
        width=24,
        i=CONTEXT,
        h=H,
        epochs=EPOCHS,
        patience=PATIENCE,
        optimizer="AdamW",
        batch=256,
        lr=0.001,
        weight_decay=0.0001,
        clip=1.0,
        tolerance_sd=0.1,
    )
    return rows, json.loads(json.dumps(meta))


def preflight():
    raw, original, sha = load()
    check(sha == trainer.MANIFEST, "manifest")
    rows, cfg = partition(original)
    data, mu, sd = scale(raw, rows, ["train"])
    ids = starts(rows, ["train"], 1, 0)
    frames = raw[ids].double()
    check(len(frames) == COUNTS["train"][1], "training frame count")
    torch.testing.assert_close(mu, frames.mean(0))
    torch.testing.assert_close(sd, frames.std(0, unbiased=False))
    train, val = [starts(rows, [k], CONTEXT, H) for k in ("train", "val")]
    check(len(train) == COUNTS["train"][2] and len(val) == COUNTS["val"][2], "starts")
    return rows, cfg, data, mu, sd, train, val


def save(net, cfg, epoch, mu, sd):
    path = OUT / "material_t13.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        config=json.dumps(cfg, sort_keys=True),
        epoch=epoch,
        mean=mu.cpu().numpy(),
        sd=sd.cpu().numpy(),
        **{"param_" + k: v.cpu().numpy() for k, v in net.state_dict().items()},
    )
    tmp.replace(path)


def train():
    check(D == "cuda", "CUDA training")
    trainer.deadline()
    trainer.RATE = float(os.environ["GPU_RATE"])
    trainer.ROOT = OUT
    _, cfg, data, mu, sd, idx, val = preflight()
    cfg.update(device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    a = args_for("t13", seed=SEED, horizon=H)
    a.name = "fit"
    folder = OUT / a.name
    folder.mkdir(exist_ok=False, parents=True)
    write(folder / "config.json", cfg)
    trainer.sanity(a, data, idx, folder, cfg, mu, sd)
    net, opt = trainer.setup(a)
    check(
        sum(p.numel() for p in net.parameters() if p.requires_grad) == PARAMS,
        "architecture",
    )
    torch.manual_seed(SEED)
    best, chosen, step, start = float("inf"), 0, 0, time.time()
    with (folder / "curve.jsonl").open("x") as f:
        for epoch in range(EPOCHS + 1):
            trainer.deadline()
            r = (
                trainer.one_epoch(a, net, opt, data, idx, step, start)
                if epoch
                else {"step": 0}
            )
            step = r["step"]
            net.eval()
            r.update(
                epoch=epoch,
                train=evaluate(data, idx, CONTEXT, H, net),
                val=evaluate(data, val, CONTEXT, H, net),
            )
            if epoch and r["val"]["mse"] < best:
                best, chosen = r["val"]["mse"], epoch
                save(net, cfg, epoch, mu, sd)
            r.update(elapsed_seconds=time.time() - start, best_epoch=chosen)
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print("five", epoch, r["train"]["mse"], r["val"]["mse"], chosen, flush=True)
            if epoch - chosen >= PATIENCE:
                break
    check(chosen > 0, "no checkpoint")
    print("FIVE COMPLETE", chosen, flush=True)


def verified_model(meta, data, mu, sd, val):
    ck = load_selection(OUT / "material_t13.npz")
    cfg = ck["config"]
    check(
        cfg == json.loads((OUT / "fit/config.json").read_text()), "checkpoint settings"
    )
    for k, v in meta.items():
        check(cfg[k] == v, "provenance " + k)
    history = [
        json.loads(line) for line in (OUT / "fit/curve.jsonl").read_text().splitlines()
    ]
    check([r["epoch"] for r in history] == list(range(len(history))), "missing epochs")
    best = min(history[1:], key=lambda r: r["val"]["mse"])
    check(best["epoch"] == ck["epoch"] == history[-1]["best_epoch"], "selection")
    check(history[-1]["epoch"] == min(EPOCHS, ck["epoch"] + PATIENCE), "unfinished fit")
    check(
        all(r["examples"] == COUNTS["train"][2] for r in history[1:]),
        "partial training",
    )
    torch.testing.assert_close(ck["mean"], mu.cpu())
    torch.testing.assert_close(ck["sd"], sd.cpu())
    net = build("t13", CONTEXT, H, 24).to(D).eval()
    net.load_state_dict(ck["model"])
    replay = evaluate(data, val, CONTEXT, H, net)
    np.testing.assert_allclose(replay["lead_mse"], best["val"]["lead_mse"], rtol=2e-4)
    return net


def score_tests():
    from material_axis_eval import evaluate as assess

    check(D == "cpu", "use CUDA_VISIBLE_DEVICES='' for replay")
    rows, meta, data, mu, sd, _, val = preflight()
    net = verified_model(meta, data, mu, sd, val)
    path = Path("data/ms.npy")
    check(hashlib.sha256(path.read_bytes()).hexdigest() == TIME_SHA, "timestamp hash")
    summary = assess(net, data, rows, np.load(path), OUT)
    for key in ("positions", "tape"):
        check(summary[key]["windows"] == COUNTS[key][2], "test coverage")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("check", "train", "score"))
    a = p.parse_args()
    if a.action == "train":
        train()
    elif a.action == "score":
        score_tests()
    else:
        print(json.dumps(preflight()[1], indent=2))
