"""Independent CPU replay of the unmodified validation set and fixed training probe."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from axis_weights import load_selection
from regularized_train import (
    ROOT,
    BATCH,
    EVERY,
    PATIENCE,
    MAX_PASSES,
    choose,
    model,
    probe,
)
from run import D, batch, check, persistence, write
from video_model import VideoTransformer
from video_train import SPLIT, SEEDS, history, paths, preflight, sha

# Zero-based channel. Report all channels as well as this diagnostic subset.
Y12 = (12 - 1) * 3 + 1


def read(p):
    return json.loads(p.read_text())


def load_trace(seed):
    folder = ROOT / f"seed_{seed}"
    records = [
        json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()
    ]
    cfg, final = read(folder / "config.json"), read(folder / "selection.json")
    total = MAX_PASSES * ((cfg["counts"]["train"]["windows"] + BATCH - 1) // BATCH)
    check(cfg["max_updates"] == total and cfg["validation_every"] == EVERY, "budget")
    check(records and records[-1]["step"] == final["stopped"] <= total, "stop mismatch")
    expected = list(range(0, final["stopped"] + 1, EVERY))
    if final["stopped"] == total and total % EVERY:
        expected.append(total)
    check([row["step"] for row in records] == expected, "incomplete curve")
    best = choose(records)
    check(
        best["step"] == final["step"] and best["val_mse"] == final["val_mse"],
        "selection",
    )
    stale = 0
    for i, row in enumerate(records):
        check(stale < PATIENCE, "ran past stop")
        stale = 0 if choose(records[: i + 1]) == row else stale + 1
        n = cfg["counts"]["train"]["windows"]
        full, part = divmod(row["step"], (n + BATCH - 1) // BATCH)
        check(row["windows"] == full * n + part * BATCH, "coverage")
        check(len(row["val_by_lead"]) == 50, "forecast length")
        np.testing.assert_allclose(row["val_mse"], np.mean(row["val_by_lead"]))
    check(final["stopped"] == total or stale == PATIENCE, "early termination")
    return records, best


def restore(seed, kind, mu=None, sd=None):
    if kind == "original":
        base, path = paths(f"video_{seed}")
        card = read(Path("video_results/scores") / f"video_{seed}.json")["checkpoint"]
        check(sha(path) == card["sha256"], "original checkpoint")
        step = card["epoch"]
        leads = history(f"video_{seed}")[step]["val"]["lead_mse"]
        net = VideoTransformer()
    else:
        check(kind == "regularized", "unknown model")
        base = ROOT / f"seed_{seed}"
        path = base / "selected.npz"
        _, best = load_trace(seed)
        step, leads = best["step"], best["val_by_lead"]
        net = model()
    state = load_selection(path)
    cfg = state["config"]
    check(
        cfg == read(base / "config.json")
        and cfg["roles_sha256"] == SPLIT
        and cfg["seed"] == seed
        and state["epoch"] == step,
        "wrong selection",
    )
    if mu is not None:
        torch.testing.assert_close(mu.cpu(), state["mean"])
        torch.testing.assert_close(sd.cpu(), state["sd"])
    net.load_state_dict(state["model"])
    return net.eval(), state, np.array(leads), sha(path)


@torch.inference_mode()
def diagnostic(net, data, starts, sd, rare=None):
    channels = []
    lead = torch.zeros(50, dtype=torch.float64)
    for ids in starts.split(BATCH):
        x, y = batch(data, ids, 30, 50)
        pred = persistence(x, 50) if net is None else net(x)
        err = (pred - y).double().square()
        lead += err.sum((0, 2))
        channels.append(err.mean(1))
    channel = torch.cat(channels).numpy()
    aggregate = channel.mean(0)
    per_lead = (lead / (len(starts) * 72)).numpy()
    np.testing.assert_allclose(per_lead.mean(), aggregate.mean())
    result = dict(
        windows=len(starts),
        mse=aggregate.mean(),
        raw_rmse=float(np.sqrt(np.mean(aggregate * sd.numpy() ** 2))),
        mse_without_y12=np.delete(aggregate, Y12).mean(),
        y12_pct=100 * aggregate[Y12] / aggregate.sum(),
        by_lead=per_lead.tolist(),
        by_channel=aggregate.tolist(),
    )
    if rare is not None:
        result.update(
            pringles_0_45_windows=int(rare.sum()),
            pringles_0_45_pct=100 * channel[rare].sum() / channel.sum(),
            mse_without_pringles_0_45=channel[~rare].mean(),
        )
    return result


def run(kinds):
    check(D == "cpu", "CPU replay requires CUDA_VISIBLE_DEVICES=''")
    rows, _, data, mu, sd, train, val = preflight()
    pos = np.concatenate(
        [
            np.full(
                r["n"] - 79, (r["object"], r["x"], r["y"]) == ("pringlesCan", 0, 45)
            )
            for r in rows
            if r["split"] == "val"
        ]
    )
    check(len(pos) == len(val) and pos.sum() == 1319, "validation pose")
    fixed = probe(train)
    for name in kinds:
        out = {}
        for seed in [None] if name == "persistence" else SEEDS:
            if seed is None:
                net, ref, digest = None, None, None
            else:
                net, _, ref, digest = restore(seed, name, mu, sd)
            metrics = diagnostic(net, data, val, sd, pos)
            if ref is not None:
                np.testing.assert_allclose(metrics["by_lead"], ref, rtol=2e-4)
            fit = diagnostic(net, data, fixed, sd)
            if name == "regularized":
                best = load_trace(seed)[1]
                np.testing.assert_allclose(fit["mse"], best["train_mse"], rtol=2e-4)
            out[str(seed)] = dict(
                checkpoint_sha256=digest, validation=metrics, probe=fit
            )
            print(
                name,
                seed,
                "train",
                fit["mse"],
                "validation",
                metrics["mse"],
                "excluding 12Y",
                metrics["mse_without_y12"],
                "raw",
                metrics["raw_rmse"],
                flush=True,
            )
        write(ROOT / f"{name}_validation.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "kinds", nargs="+", choices=["persistence", "original", "regularized"]
    )
    run(parser.parse_args().kinds)
