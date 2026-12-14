"""Freeze the best validation epoch, measure branch ablations, and refit once."""

import json
import numpy as np
import torch
from debug_models import build
from debug_refit import refit_selected
from debug_train import ROOT, MANIFEST
from run import load, check, scale, starts, evaluate, write, D


def main():
    folder = ROOT / "attention"
    cfg = json.loads((folder / "config.json").read_text())
    curve = [
        json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()
    ]
    best = min(curve, key=lambda r: r["val"]["mse"])
    ep = best["epoch"]
    check(
        (folder / "val.json").exists()
        and (curve[-1]["epoch"] == cfg["epochs"] or curve[-1]["epoch"] - ep >= 10),
        "incomplete training",
    )
    check(
        (cfg["kind"], cfg["i"], cfg["h"], cfg["width"], cfg["seed"])
        == ("transformer", 30, 10, 24, 42),
        "selection mismatch",
    )
    raw, rows, sha = load()
    check(sha == MANIFEST == cfg["source_manifest"], "split mismatch")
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
    np.testing.assert_allclose(result["full"]["mse"], best["val"]["mse"], rtol=1e-5)
    write(folder / "ablation.json", result)
    print("Locked epoch", ep, flush=True)
    refit_selected(folder, cfg, ep, raw, rows, sha)
    print("REFIT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
