"""Matched ablations. Train on Runpod, then replay locked checkpoints separately."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from axis_weights import load_selection
from grasp_context import context_table, differences, lag_scales
from run import batch, check, starts, write
from transfer_channel import ChannelTransformer
from transfer_train import (
    BATCH,
    budget,
    criterion,
    fit,
    metrics,
    read,
    validation_masks,
)
from video_train import SEEDS, preflight, sha

ROOT = Path("grasp_results")
ARMS = {
    "baseline": (False, False),
    "context": (True, False),
    "loss": (False, True),
    "combined": (True, True),
}


def train(arms):
    check(
        os.getenv("RUNPOD_POD_ID") and torch.cuda.is_available(), "Runpod GPU required"
    )
    budget()
    prepared = preflight()
    rows, _, data, _, sd, ids, val = prepared
    _, masks = validation_masks(rows, data.device)
    base = metrics(None, data, val, sd, masks)
    contexts = context_table(rows, data, {"train", "val"})
    scales = lag_scales(data, ids)
    ROOT.mkdir(exist_ok=True)
    for name in arms:
        physics, dynamics = ARMS[name]
        for seed in SEEDS:
            out = ROOT / f"{name}_{seed}"
            if (out / "selection.json").exists():
                verify(out, name, seed)
                continue
            fit(
                "robust",
                seed,
                prepared,
                base,
                output=out,
                context=contexts if physics else None,
                scales=scales if dynamics else None,
            )


def verify(out, name, seed):
    file = out / "selected.npz"
    info = read(out / "selection.json")
    check(sha(file) == info["sha256"], "checkpoint changed")
    saved = load_selection(file)
    cfg = saved["config"]
    check(
        cfg["experiment"] == out.name
        and cfg["seed"] == seed
        and (cfg["physics"], cfg["lag_scales"] is not None) == ARMS[name],
        "wrong arm or seed",
    )
    return saved


@torch.inference_mode()
def evaluate(net, data, ids, contexts, *, keep=None):
    # Pool over all windows and channels. Compare late motion against zero change.
    totals = torch.zeros(7, device=data.device, dtype=torch.float64)
    for idx in ids.split(BATCH):
        x, y = batch(data, idx, 30, 50)
        p = net(x, contexts[idx] if contexts is not None else None)
        if keep is not None:
            x, y, p = (a.index_select(-1, keep) for a in (x, y, p))
        err = (p - y).double()
        dp = differences(p[:, 9:].double(), 1)
        dy = differences(y[:, 9:].double(), 1)
        totals += torch.stack(
            [
                err.square().sum(),
                err[:, -1].square().sum(),
                (x[:, -1:] - y).double().square().sum(),
                dp.square().sum(),
                dy.square().sum(),
                (dp * dy).sum(),
                (dp - dy).square().sum(),
            ]
        )
    check(torch.isfinite(totals).all(), "nonfinite score")
    err, final, base, p2, y2, dot, delta = totals.tolist()
    n = len(ids) * (data.size(-1) if keep is None else len(keep))
    return dict(
        windows=len(ids),
        mse=err / (50 * n),
        mse50=final / n,
        persistence_mse=base / (50 * n),
        late_change_mse=delta / (40 * n),
        late_zero_change_mse=y2 / (40 * n),
        late_rms_ratio=(p2 / y2) ** 0.5 if y2 else None,
        late_cosine=dot / (p2 * y2) ** 0.5 if p2 * y2 else None,
    )


def freeze(arms, meta, mu, sd):
    """Verify each validation minimum and pin the exact selections before testing."""
    saved, runs = {}, {}
    for arm in arms:
        for seed in SEEDS:
            out = ROOT / f"{arm}_{seed}"
            ck = verify(out, arm, seed)
            cfg = ck["config"]
            check(cfg == read(out / "config.json"), "config mismatch")
            check(cfg["roles_sha256"] == meta["roles_sha256"], "split mismatch")
            torch.testing.assert_close(ck["mean"], mu.cpu())
            torch.testing.assert_close(ck["sd"], sd.cpu())
            curve = [
                json.loads(s) for s in (out / "curve.jsonl").read_text().splitlines()
            ]
            check(curve[0]["step"] == 0, "missing persistence validation")
            for row in curve:
                np.testing.assert_allclose(
                    criterion(row["val"], curve[0]["val"]), row["score"], rtol=1e-9
                )
            best = min(curve, key=lambda row: row["score"])
            info = read(out / "selection.json")
            check(
                info["step"] == ck["epoch"] == best["step"]
                and info["score"] == best["score"]
                and info["validation_mse"] == best["val"]["mse"]
                and info["stopped"] == curve[-1]["step"],
                "validation selection mismatch",
            )
            runs[out.name] = info
            saved[arm, seed] = ck
    suffix = "" if set(arms) == set(ARMS) else "_" + "_".join(sorted(arms))
    path = ROOT / f"frozen{suffix}.json"
    lock = dict(roles_sha256=meta["roles_sha256"], runs=runs)
    if path.exists():
        check(read(path) == lock, "frozen selections changed")
    else:
        write(path, lock)
    return saved


def score(arms):
    rows, meta, data, mu, sd, _, _ = preflight()
    saved = freeze(arms, meta, mu, sd)
    print(f"Frozen {len(saved)} validation selections", flush=True)
    for role in ("positions", "tape"):
        ids = starts(rows, [role], 30, 50)
        ctx = context_table(rows, data, {role})
        for (arm, seed), ck in saved.items():
            physics = ARMS[arm][0]
            net = ChannelTransformer(physics=physics).to(data.device)
            net.load_state_dict(ck["model"])
            result = evaluate(net.eval(), data, ids, ctx if physics else None)
            write(ROOT / f"{arm}_{seed}" / f"{role}.json", result)
            print(role, arm, seed, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "score"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["combined"])
    args = parser.parse_args()
    (train if args.action == "train" else score)(args.arms)
