"""One million trainable parameters, 30 observations and 50 forecasts."""

import argparse
import os
from pathlib import Path
from statistics import mean

import torch

from axis_weights import load_selection
from grasp_context import context_table
from grasp_study import evaluate
from run import check, write
from transfer_train import budget, fit, metrics, read, validation_masks
from video_train import SEEDS, preflight, save
from width_study import TOTAL, evaluate_saved, model, verify

ROOT = Path("million_results")
WIDTH = 264
PARAMS = 1_000_000
HIDDEN = dict(local_hidden=312, ff_hidden=520, context_hidden=324)
RECIPES = {
    "control": dict(
        peak_lr=0.001, ema_decay=0, gain_sd=0, model=dict(**HIDDEN, dropout=0.10)
    ),
    "ema": dict(
        peak_lr=0.0004, ema_decay=0.995, gain_sd=0, model=dict(**HIDDEN, dropout=0.10)
    ),
    "gain": dict(
        peak_lr=0.0004,
        ema_decay=0.995,
        gain_sd=0.30,
        model=dict(**HIDDEN, dropout=0.20),
    ),
}


def folder(recipe, seed):
    return ROOT / f"{recipe}_{seed}"


def validate(recipe, seed, meta, mu, sd, base):
    out = folder(recipe, seed)
    ck, selection = verify(
        WIDTH, seed, meta, mu, sd, base, out=out, recipe=RECIPES[recipe]
    )
    last = load_selection(out / "final.npz")
    cfg = ck["config"]
    check(
        cfg["params"] == PARAMS
        and cfg["lr"] == RECIPES[recipe]["peak_lr"]
        and cfg == last["config"]
        and last["epoch"] == TOTAL,
        "wrong model or schedule",
    )
    for snapshot in (ck, last):
        torch.testing.assert_close(snapshot["mean"], mu.cpu())
        torch.testing.assert_close(snapshot["sd"], sd.cpu())
        model(snapshot, "cpu")
    check(
        read(out / "final_train.json")["windows"] == meta["counts"]["train"]["windows"],
        "missing training windows",
    )
    return ck, selection


def train():
    check(
        os.getenv("RUNPOD_POD_ID") and torch.cuda.is_available(), "Runpod GPU required"
    )
    budget()
    prepared = preflight()
    rows, meta, data, mu, sd, ids, val = prepared
    _, masks = validation_masks(rows, data.device)
    base = metrics(None, data, val, sd, masks)
    ctx = context_table(rows, data, {"train", "val"})
    ROOT.mkdir(exist_ok=True)
    check(not (ROOT / "frozen.json").exists(), "already frozen")
    write(ROOT / "validation_persistence.json", base)
    for recipe, options in RECIPES.items():
        for seed in SEEDS:
            out = folder(recipe, seed)
            if out.exists():
                validate(recipe, seed, meta, mu, sd, base)
                continue
            print("START", out.name, flush=True)
            net = fit(
                "robust",
                seed,
                prepared,
                base,
                context=ctx,
                output=out,
                width=WIDTH,
                early_stop=False,
                recipe=options,
            )
            budget()
            save(out / "final.npz", net, read(out / "config.json"), TOTAL, mu, sd)
            result = evaluate(net, data, ids, ctx)
            write(out / "final_train.json", result)
            print(out.name, "full train, final step", result["mse"], flush=True)
            del net


def lock(meta, mu, sd, *, create=False):
    base = read(ROOT / "validation_persistence.json")
    saved, runs = {}, {}
    for recipe in RECIPES:
        for seed in SEEDS:
            key = folder(recipe, seed).name
            saved[recipe, seed], runs[key] = validate(recipe, seed, meta, mu, sd, base)
    scores = {
        recipe: mean(runs[folder(recipe, s).name]["score"] for s in SEEDS)
        for recipe in RECIPES
    }
    record = dict(
        split=meta["roles_sha256"],
        runs=runs,
        recipes=list(RECIPES),
        validation_scores=scores,
        selected_recipe=min(scores, key=scores.get),
    )
    path = ROOT / "frozen.json"
    if create and not path.exists():
        write(path, record)
    check(read(path) == record, "changed selection")
    return saved, record


@torch.inference_mode()
def score():
    rows, meta, data, mu, sd, _, val = preflight()
    saved, record = lock(meta, mu, sd, create=True)
    print(
        "Frozen",
        len(saved),
        "checkpoints. Selected",
        record["selected_recipe"],
        flush=True,
    )
    evaluate_saved(rows, data, val, sd, saved, record, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "score"))
    args = parser.parse_args()
    (train if args.action == "train" else score)()
