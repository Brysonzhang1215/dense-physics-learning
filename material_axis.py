"""Issue 4. Train one surface-restricted T1 + T3 and evaluate it on three separate shifts."""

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
SEED, GROUP_SEED, EPOCHS = 42, 43, 20


def digest(rows):
    return hashlib.sha256(
        json.dumps([(r["id"], r["split"]) for r in rows]).encode()
    ).hexdigest()


def partition(source):
    rows, held = split(source)
    check(digest(rows) == FROZEN, "frozen material roles changed")
    allowed = sorted({position(r) for r in rows if r["split"] == "train"})
    valid = sorted(
        allowed[i]
        for i in np.random.default_rng(GROUP_SEED).choice(
            len(allowed), 4, replace=False
        )
    )
    sub = [
        dict(r, split="val" if position(r) in valid else "train")
        for r in rows
        if r["split"] == "train"
    ]
    check(len(allowed) == 37 and len(sub) == 1025, "original pool")
    check(
        all(
            r["object"] in {"woodBar", "woodBarPaper"} and position(r) not in held
            for r in sub
        ),
        "material leakage",
    )
    train_positions = {position(r) for r in sub if r["split"] == "train"}
    check(
        len(train_positions) == 33 and train_positions.isdisjoint(valid),
        "inner leakage",
    )

    def poses(label):
        return {(*position(r), r["angle"]) for r in rows if r["split"] == label}

    check(poses("train") == poses("tape_familiar"), "unmatched tape pose")
    check(poses("paper") == poses("wood") == poses("tape_new"), "position shift")
    meta = dict(
        source_manifest=trainer.MANIFEST,
        roles_sha256=FROZEN,
        inner_sha256=digest(sub),
        held_xy=held,
        validation_xy=valid,
        role_counts=dict(Counter(r["split"] for r in rows)),
        seed=SEED,
        validation_seed=GROUP_SEED,
        kind="t13",
        params=12876,
        width=24,
        i=30,
        h=30,
        optimizer="AdamW",
        batch=256,
        lr=0.001,
        weight_decay=0.0001,
        clip=1.0,
        tolerance_sd=0.1,
    )
    return rows, sub, meta


def training_data(raw, rows):
    data, mu, sd = scale(raw, rows, ["train"])
    frames = starts(rows, ["train"], 1, 0)
    idx = starts(rows, ["train"], 30, 30)
    check(
        len(idx) == sum(r["n"] - 59 for r in rows if r["split"] == "train"),
        "training starts",
    )
    direct = raw[frames].double()
    torch.testing.assert_close(mu, direct.mean(0))
    torch.testing.assert_close(sd, direct.std(0, unbiased=False))
    return data, mu, sd, idx, len(frames)


def preflight():
    raw, original, sha = load()
    check(sha == trainer.MANIFEST, "data manifest")
    rows, sub, meta = partition(original)
    counts = {}
    for stage, records in (("selection", sub), ("refit", rows)):
        _, _, _, idx, n = training_data(raw, records)
        counts[stage] = dict(
            train_frames=n,
            train_windows=len(idx),
            train_trials=sum(r["split"] == "train" for r in records),
        )
    counts["selection"].update(
        validation_windows=len(starts(sub, ["val"], 30, 30)),
        validation_trials=sum(r["split"] == "val" for r in sub),
    )
    check(
        (counts["refit"]["train_frames"], counts["refit"]["train_windows"])
        == (214081, 153606),
        "protocol mismatch",
    )
    return raw, rows, sub, dict(meta, counts=counts)


def stage(raw, records, meta, name, epochs):
    trainer.deadline()
    folder = OUT / name
    folder.mkdir(exist_ok=False, parents=True)
    data, mu, sd, idx, _ = training_data(raw, records)
    val = starts(records, ["val"], 30, 30) if name == "selection" else None
    a = args_for("t13", seed=SEED)
    a.name = name
    a.epochs = epochs
    cfg = dict(
        meta,
        stage=name,
        epochs=epochs,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )
    write(folder / "config.json", cfg)
    trainer.sanity(a, data, idx, folder, cfg, mu, sd)
    net, opt = trainer.setup(a)
    check(sum(v.numel() for v in net.parameters()) == 12876, "architecture")
    torch.manual_seed(SEED)
    best, chosen, step, start = float("inf"), None, 0, time.time()
    with (folder / "curve.jsonl").open("x") as f:
        for epoch in range(epochs + 1):
            trainer.deadline()
            r = (
                trainer.one_epoch(a, net, opt, data, idx, step, start)
                if epoch
                else {"step": 0}
            )
            step = r["step"]
            net.eval()
            r.update(epoch=epoch, train=evaluate(data, idx, 30, 30, net))
            if val is not None:
                r["val"] = evaluate(data, val, 30, 30, net)
                if epoch and r["val"]["mse"] < best:
                    best, chosen = r["val"]["mse"], epoch
            r["elapsed_seconds"] = time.time() - start
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print(
                name,
                epoch,
                r["train"]["mse"],
                r.get("val", {}).get("mse"),
                chosen,
                flush=True,
            )
    if val is not None:
        return chosen
    np.savez_compressed(
        OUT / "material_t13.npz",
        config=json.dumps(cfg, sort_keys=True),
        epoch=epochs,
        mean=mu.cpu().numpy(),
        sd=sd.cpu().numpy(),
        **{"param_" + k: v.cpu().numpy() for k, v in net.state_dict().items()},
    )


def train():
    check(D == "cuda", "CUDA required for training")
    trainer.ROOT = OUT
    trainer.RATE = float(os.environ["GPU_RATE"])
    raw, rows, sub, meta = preflight()
    chosen = stage(raw, sub, meta, "selection", EPOCHS)
    check(1 <= chosen <= EPOCHS, "selection")
    stage(raw, rows, meta, "refit", chosen)
    print("MATERIAL COMPLETE", chosen, flush=True)


def verified_model(raw, rows, meta):
    ck = load_selection(OUT / "material_t13.npz")
    cfg = ck["config"]
    check(
        cfg == json.loads((OUT / "refit/config.json").read_text()),
        "checkpoint settings",
    )
    selection_cfg = json.loads((OUT / "selection/config.json").read_text())
    check(
        selection_cfg == dict(cfg, stage="selection", epochs=EPOCHS),
        "selection settings",
    )
    for key, value in json.loads(json.dumps(meta)).items():
        check(cfg[key] == value, "provenance " + key)
    history = [
        json.loads(line)
        for line in (OUT / "selection/curve.jsonl").read_text().splitlines()
    ]
    check(
        [r["epoch"] for r in history] == list(range(EPOCHS + 1)), "missing validation"
    )
    best = min(history[1:], key=lambda r: r["val"]["mse"])
    check(
        best["epoch"] == ck["epoch"] == cfg["epochs"] and cfg["stage"] == "refit",
        "duration",
    )
    data, mu, sd, idx, _ = training_data(raw, rows)
    torch.testing.assert_close(ck["mean"], mu.cpu())
    torch.testing.assert_close(ck["sd"], sd.cpu())
    net = build("t13", 30, 30, 24).to(D).eval()
    net.load_state_dict(ck["model"])
    history = [
        json.loads(line)
        for line in (OUT / "refit/curve.jsonl").read_text().splitlines()
    ]
    check(
        [r["epoch"] for r in history] == list(range(ck["epoch"] + 1))
        and not any("val" in r for r in history),
        "refit",
    )
    return net, data


def audit_previous():
    """Prove why the existing architecture and material weights cannot be reused."""
    from axis_train import SPLIT, verified_data

    rows, _, mu, sd, train, val = verified_data()
    surfaces = Counter(r["object"] for r in rows if r["split"] == "train")
    check(surfaces["woodBarTape"] > 0, "unexpected historical split")
    models = {}
    for seed in (42, 43, 44):
        name = f"t13_{seed}"
        path = Path(f"axis_results/models/{name}.npz")
        ck = load_selection(path)
        cfg = ck["config"]
        check(
            cfg["source_manifest"] == trainer.MANIFEST
            and cfg["split_sha"] == SPLIT
            and (cfg["kind"], cfg["seed"], cfg["train"], cfg["val"])
            == ("t13", seed, len(train), len(val)),
            "original configuration",
        )
        torch.testing.assert_close(ck["mean"], mu.cpu())
        torch.testing.assert_close(ck["sd"], sd.cpu())
        models[name] = dict(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), epoch=ck["epoch"]
        )
    prior = json.loads(Path("debug_results/material/h30/config.json").read_text())
    check(
        prior["roles_sha256"] == FROZEN and prior["kind"] == "transformer",
        "prior material protocol",
    )
    return dict(
        mixed_models=models,
        mixed_scaler_verified=True,
        mixed_training_trials=dict(surfaces),
        mixed_split_sha256=SPLIT,
        previous_material_architecture=prior["kind"],
        material_protocol=preflight()[-1],
    )


def score_tests():
    from material_axis_eval import evaluate as assess

    check(D == "cpu", "run this replay with CUDA_VISIBLE_DEVICES=''")
    raw, rows, sub, meta = preflight()
    net, data = verified_model(raw, rows, meta)
    path = Path("data/ms.npy")
    check(hashlib.sha256(path.read_bytes()).hexdigest() == TIME_SHA, "timestamp hash")
    summary = assess(net, data, rows, np.load(path), OUT)
    check(sum(v["windows"] for v in summary.values()) == 157689, "test coverage")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("train", "check", "score"))
    a = p.parse_args()
    if a.action == "train":
        train()
    elif a.action == "score":
        score_tests()
    else:
        print(json.dumps(audit_previous(), indent=2))
