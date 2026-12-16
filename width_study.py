"""Matched 30→50 context-only width experiment. Training requires Runpod."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from axis_weights import load_selection
from grasp_context import context_table
from grasp_study import evaluate
from material_axis import COUNTS
from run import check, starts, write
from transfer_channel import ChannelTransformer
from transfer_train import (
    BATCH,
    EVERY,
    PASSES,
    budget,
    criterion,
    fit,
    metrics,
    read,
    validation_masks,
)
from video_train import SEEDS, preflight, save, sha

ROOT = Path("width_results")
WIDTHS = (48, 96, 192)
TOTAL = PASSES * math.ceil(COUNTS["train"][2] / BATCH)


def folder(width, seed):
    return ROOT / f"w{width}_{seed}"


def train():
    check(
        os.getenv("RUNPOD_POD_ID") and torch.cuda.is_available(), "Runpod GPU required"
    )
    budget()
    prepared = preflight()
    rows, meta, data, mu, sd, train_ids, val = prepared
    _, masks = validation_masks(rows, data.device)
    base = metrics(None, data, val, sd, masks)
    ctx = context_table(rows, data, {"train", "val"})
    ROOT.mkdir(exist_ok=True)
    write(ROOT / "validation_persistence.json", base)
    for width in WIDTHS:
        for seed in SEEDS:
            out = folder(width, seed)
            if out.exists():
                verify(width, seed, meta, mu, sd, base)
                check(
                    (out / "final_train.json").exists(), "missing final training scores"
                )
                continue
            print("START", out.name, flush=True)
            net = fit(
                "robust",
                seed,
                prepared,
                base,
                context=ctx,
                output=out,
                width=width,
                early_stop=False,
            )
            budget()
            save(out / "final.npz", net, read(out / "config.json"), TOTAL, mu, sd)
            end = evaluate(net, data, train_ids, ctx)
            write(out / "final_train.json", end)
            print(out.name, "full train, final step", end["mse"], flush=True)
            del net


def verify(width, seed, meta, mu, sd, base, *, out=None, recipe=None):
    out = folder(width, seed) if out is None else out
    ck = load_selection(out / "selected.npz")
    cfg = ck["config"]
    selection = read(out / "selection.json")
    check(
        cfg == read(out / "config.json")
        and cfg["experiment"] == out.name
        and cfg["seed"] == seed
        and cfg["width"] == width
        and cfg.get("recipe") == recipe
        and cfg["physics"]
        and cfg["kind"] == "robust"
        and cfg["lag_scales"] is None
        and cfg["roles_sha256"] == meta["roles_sha256"]
        and cfg["patience"] is None
        and cfg["epochs"] == PASSES
        and cfg["batch"] == BATCH,
        "wrong experiment config",
    )
    torch.testing.assert_close(ck["mean"], mu.cpu())
    torch.testing.assert_close(ck["sd"], sd.cpu())
    curve = [
        json.loads(line) for line in (out / "curve.jsonl").read_text().splitlines()
    ]
    check(
        [r["step"] for r in curve] == [*range(0, TOTAL, EVERY), TOTAL], "check schedule"
    )
    check(curve[-1]["windows"] == PASSES * COUNTS["train"][2], "incomplete training")
    for r in curve:
        np.testing.assert_allclose(criterion(r["val"], base), r["score"], rtol=1e-9)
    best = min(curve, key=lambda r: r["score"])
    check(
        selection["step"] == best["step"] == ck["epoch"]
        and selection["stopped"] == TOTAL
        and selection["score"] == best["score"]
        and selection["validation_mse"] == best["val"]["mse"]
        and sha(out / "selected.npz") == selection["sha256"],
        "validation selection",
    )
    check((out / "final.npz").is_file(), "missing final snapshot")
    return ck, dict(**selection, final_sha256=sha(out / "final.npz"))


def lock(meta, mu, sd, *, create=False):
    base = read(ROOT / "validation_persistence.json")
    saved, runs = {}, {}
    for w in WIDTHS:
        for s in SEEDS:
            saved[w, s], runs[folder(w, s).name] = verify(w, s, meta, mu, sd, base)
    scores = {
        str(w): mean(runs[folder(w, s).name]["score"] for s in SEEDS) for w in WIDTHS
    }
    record = dict(
        split=meta["roles_sha256"],
        runs=runs,
        validation_scores=scores,
        selected_width=int(min(scores, key=scores.get)),
    )
    path = ROOT / "frozen.json"
    if create and not path.exists():
        write(path, record)
    check(read(path) == record, "frozen selections changed")
    return saved, record


def model(ck, device):
    width = ck["config"]["width"]
    options = ck["config"].get("recipe", {}).get("model", {})
    net = ChannelTransformer(physics=True, width=width, **options)
    net.load_state_dict(ck["model"])
    check(sum(p.numel() for p in net.parameters()) == ck["config"]["params"], "size")
    return net.eval().to(device)


@torch.inference_mode()
def score():
    rows, meta, data, mu, sd, _, val = preflight()
    saved, record = lock(meta, mu, sd, create=True)
    print(
        "Frozen",
        len(saved),
        "validation checkpoints. Selected width",
        record["selected_width"],
        flush=True,
    )
    evaluate_saved(rows, data, val, sd, saved, record, folder)


@torch.inference_mode()
def evaluate_saved(rows, data, val, sd, saved, record, folder):
    for role in ("train", "positions", "tape"):
        ids = starts(rows, [role], 30, 50)
        check(len(ids) == COUNTS[role][2], "split size")
        ctx = context_table(rows, data, {role, "val"})
        for (w, s), ck in saved.items():
            net = model(ck, data.device)
            if role == "train":
                replay = metrics(net, data, val, sd, context=ctx)
                np.testing.assert_allclose(
                    replay["mse"],
                    record["runs"][folder(w, s).name]["validation_mse"],
                    rtol=2e-4,
                )
            result = evaluate(net, data, ids, ctx)
            write(folder(w, s) / f"{role}.json", result)
            print(role, w, s, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "score"))
    args = parser.parse_args()
    (train if args.action == "train" else score)()
