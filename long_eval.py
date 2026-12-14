"""Lock a direct tactile Transformer by validation MSE, then refit for outer tests."""

import argparse
import json
import numpy as np
import torch

from debug_models import build
from debug_refit import refit_selected
from debug_train import ROOT, MANIFEST, deadline
from run import load, check, scale, starts, evaluate, write, D

BASE = ROOT / "long30"
WIDTHS = (24, 48)


def experiment(horizon):
    if horizon == 30:
        return BASE, WIDTHS
    if horizon == 50:
        # Carry forward one width, fixed by the earlier 30-step validation set.
        previous = json.loads((BASE / "selection.json").read_text())
        check(previous == select()[1], "30-step selection changed")
        return ROOT / "long50", (previous["winner"]["width"],)
    raise ValueError("Expected 30 or 50 forecast frames")


def read_selection(width, horizon, base):
    folder = base / f"w{width}"
    cfg = json.loads((folder / "config.json").read_text())
    curve = [
        json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()
    ]
    best = min(curve, key=lambda r: r["val"]["mse"])
    ep = best["epoch"]
    check(
        (cfg["kind"], cfg["i"], cfg["h"], cfg["width"], cfg["seed"], cfg["epochs"])
        == ("transformer", 30, horizon, width, 42, 30)
        and cfg["source_manifest"] == MANIFEST
        and not cfg["alt"],
        "selection mismatch",
    )
    check(
        ep > 0
        and curve[-1]["best_epoch"] == ep
        and (curve[-1]["epoch"] == cfg["epochs"] or curve[-1]["epoch"] - ep == 10)
        and all(
            r["epoch"] == n and r["examples"] == cfg["train"]
            for n, r in enumerate(curve[1:], 1)
        ),
        "incomplete training",
    )
    val = json.loads((folder / "val.json").read_text())
    np.testing.assert_allclose(val["trained"]["mse"], best["val"]["mse"], rtol=1e-5)
    return cfg, dict(width=width, epoch=ep, mse=best["val"]["mse"])


def select(horizon=30):
    base, widths = experiment(horizon)
    candidates = [read_selection(w, horizon, base) for w in widths]
    for k in ("split_sha", "train", "val", "batch", "lr"):
        check(len({cfg[k] for cfg, _ in candidates}) == 1, "training mismatch")
    # Lowest full-horizon MSE. Prefer the smaller model in an exact tie.
    cfg, best = min(candidates, key=lambda item: item[1]["mse"])
    return cfg, dict(winner=best, candidates=[r for _, r in candidates])


def main(horizon=30):
    deadline()
    base, _ = experiment(horizon)
    cfg, decision = select(horizon)
    folder = base / f"w{cfg['width']}"
    ep = decision["winner"]["epoch"]
    check(not (base / "selection.json").exists(), "selection already frozen")
    raw, rows, sha = load()
    check(sha == MANIFEST, "split mismatch")
    i, h = cfg["i"], cfg["h"]
    data, mu, sd = scale(raw, rows, ["train"])
    ids = starts(rows, ["val"], i, h)
    net = build(cfg["kind"], i, h, cfg["width"]).to(D)
    ck = torch.load(folder / "best.pt", map_location=D, weights_only=True)
    check(
        ck["epoch"] == ep
        and ck["config"] == cfg
        and torch.equal(ck["sd"], sd)
        and torch.equal(ck["mean"], mu),
        "checkpoint mismatch",
    )
    net.load_state_dict(ck["model"])
    net.eval()
    result = {}
    for name, fn in [
        ("full", net),
        ("attention_disabled", lambda x: net(x, use_attention=False)),
        ("linear_only", lambda x: net(x, linear_only=True)),
    ]:
        result[name] = evaluate(data, ids, i, h, fn)
        print(name, result[name]["mse"], flush=True)
    np.testing.assert_allclose(
        result["full"]["mse"], decision["winner"]["mse"], rtol=1e-5
    )
    write(folder / "ablation.json", result)
    write(base / "selection.json", decision)
    print("Locked", decision, flush=True)
    refit_selected(folder, cfg, ep, raw, rows, sha)
    print("REFIT COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", choices=(30, 50), type=int, default=30)
    main(parser.parse_args().horizon)
