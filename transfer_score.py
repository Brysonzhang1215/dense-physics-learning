"""Lock all validation decisions, then score each candidate, seed and transfer task."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from axis_weights import load_selection
from material_axis import COUNTS, TIME_SHA
from run import D, batch, check, write
from transfer_model import build
from transfer_train import (
    ROOT,
    KINDS,
    BATCH,
    EVERY,
    PASSES,
    PATIENCE,
    criterion,
    metrics,
    folder,
    read,
    validation_masks,
)
from video_train import SEEDS, SPLIT, TOLERANCES, preflight, sha

CONDITIONS = ("positions", "tape")
EXAMPLES = Path("video_results/examples.json")
EXAMPLE_SHA = "7cd83484ccd814ba396ad552a41f741c183a6ce9f9341c4c7eaad74b978efa26"
MODELS = (*KINDS, "ensemble")


def selection(kind, seed):
    p = folder(kind, seed)
    cfg = read(p / "config.json")
    check(
        cfg["kind"] == kind and cfg["seed"] == seed and cfg["roles_sha256"] == SPLIT,
        "split or model",
    )
    trace = [json.loads(line) for line in (p / "curve.jsonl").read_text().splitlines()]
    info = read(p / "selection.json")
    base = read(ROOT / "persistence_validation.json")
    steps = (COUNTS["train"][2] + BATCH - 1) // BATCH
    stale = 0
    best = None
    for i, r in enumerate(trace):
        check(
            stale < PATIENCE and r["step"] == min(i * EVERY, PASSES * steps),
            "check schedule",
        )
        full, partial = divmod(r["step"], steps)
        check(r["windows"] == full * COUNTS["train"][2] + partial * BATCH, "coverage")
        np.testing.assert_allclose(r["score"], criterion(r["val"], base), rtol=1e-10)
        if best is None or r["score"] < best["score"]:
            best, stale = r, 0
        else:
            stale += 1
    check(
        trace[-1]["step"] == info["stopped"]
        and (stale == PATIENCE or info["stopped"] == PASSES * steps),
        "stop",
    )
    check(best["step"] == info["step"] and best["score"] == info["score"], "selection")
    check(info["sha256"] == sha(p / "selected.npz"), "checkpoint hash")
    return best, info


def freeze(kinds=KINDS, path=ROOT / "frozen.json"):
    runs = [selection(k, s)[1] for k in kinds for s in SEEDS]
    ranking = {k: mean(r["score"] for r in runs if r["kind"] == k) for k in kinds}
    locked = dict(
        runs=runs, validation_scores=ranking, primary=min(ranking, key=ranking.get)
    )
    if path.exists():
        check(read(path) == locked, "locked checkpoints changed")
    else:
        write(path, locked)
    return locked


def restore(k, seed, device, mu, sd):
    best, _ = selection(k, seed)
    p = folder(k, seed)
    ck = load_selection(p / "selected.npz")
    check(
        ck["epoch"] == best["step"] and ck["config"] == read(p / "config.json"),
        "config or step",
    )
    torch.testing.assert_close(ck["mean"], mu.cpu())
    torch.testing.assert_close(ck["sd"], sd.cpu())
    net = build(k)
    net.load_state_dict(ck["model"])
    return net.eval().to(device)


def history_examples():
    check(sha(EXAMPLES) == EXAMPLE_SHA, "changed example selection")
    return read(EXAMPLES)


@torch.inference_mode()
def score_condition(nets, data, rows, c, mu, sd, examples):
    trials = [r for r in rows if r["split"] == c]
    n = [r["n"] - 79 for r in trials]
    check((len(n), sum(n)) == (COUNTS[c][0], COUNTS[c][2]), "population")
    ids = torch.cat(
        [torch.arange(r["start"], r["start"] + w) for r, w in zip(trials, n)]
    )
    lookup = {j: i for i, j in enumerate(ids.tolist())}
    chosen = {lookup[e["start"]]: e for e in examples if e["condition"] == c}

    def empty():
        return torch.zeros((4, 50), dtype=torch.float64, device=data.device)

    models = list(nets) + (["ensemble"] if len(nets) > 1 else [])
    sums = {k: empty() for k in models}
    traces = {k: {} for k in models}
    sse = {k: [] for k in models}
    for i, starts in enumerate(ids.to(data.device).split(BATCH)):
        x, y = batch(data, starts, 30, 50)
        preds = {k: net(x) for k, net in nets.items()}
        if len(nets) > 1:
            preds["ensemble"] = torch.stack(list(preds.values())).mean(0)
        for k, pred in preds.items():
            err = pred - y
            a = err.abs()
            sq = err.double().square()
            sums[k] += torch.stack(
                [
                    sq.sum((0, 2)),
                    *((a <= v).sum((0, 2)) for v in TOLERANCES),
                    (sq * sd.square()).sum((0, 2)),
                ]
            )
            sse[k].append(torch.stack((sq.sum((1, 2)), sq[:, -1].sum(1)), dim=-1))
            for ix, e in chosen.items():
                j = ix - i * BATCH
                if 0 <= j < len(starts):
                    check(int(starts[j]) == e["start"], "origin")
                    axis = slice((e["taxel"] - 1) * 3, e["taxel"] * 3)
                    traces[k][e["id"]] = {
                        "forecast": (pred[j, :, axis].double() * sd[axis] + mu[axis])
                        .cpu()
                        .tolist()
                    }
    out = {}
    for k in models:
        arr = sums[k].cpu().numpy()
        check(np.isfinite(arr).all() and len(traces[k]) == len(chosen), "invalid score")
        chunks = torch.cat(sse[k]).cpu().split(n)
        out[k] = dict(
            windows=sum(n),
            sse=arr[0].tolist(),
            hits005=arr[1].astype(int).tolist(),
            hits010=arr[2].astype(int).tolist(),
            raw_sse=arr[3].tolist(),
            traces=traces[k],
            trials=[
                dict(
                    trial=r["id"],
                    windows=w,
                    sse=float(v[:, 0].sum()),
                    sse50=float(v[:, 1].sum()),
                )
                for r, w, v in zip(trials, n, chunks)
            ],
        )
    return out


def replay(seeds, kinds):
    frozen = freeze()
    print("LOCKED", frozen["primary"], frozen["validation_scores"], flush=True)
    rows, _, data, mu, sd, _, val = preflight()
    check(sha(Path("data/ms.npy")) == TIME_SHA, "timestamps")
    examples = history_examples()
    _, mask = validation_masks(rows, D)
    out = ROOT / "scores"
    out.mkdir(exist_ok=True)
    for s in seeds:
        nets = {k: restore(k, s, D, mu, sd) for k in kinds}
        for k, net in nets.items():
            result = metrics(net, data, val, sd, mask)
            best, _ = selection(k, s)
            np.testing.assert_allclose(result["leads"], best["val"]["leads"], rtol=2e-4)
        for c in CONDITIONS:
            results = score_condition(
                nets, data, rows, c, mu, sd, examples if s == 42 else []
            )
            write(out / f"{c}_{s}.json", results)
            print(
                c,
                s,
                {
                    k: round(sum(v["sse"]) / (v["windows"] * 3600), 8)
                    for k, v in results.items()
                },
                flush=True,
            )
    print("SCORING COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        print(freeze()["primary"])
    else:
        replay(SEEDS, KINDS)
