"""Compare direct 50-frame forecasts with two open-loop 30-frame calls.

Uses the old inner validation selections (never refits) and only origins eligible
for 50 future frames. Both models keep the same initial observations.
"""

import argparse
import csv

import numpy as np
import torch

from axis_eval import read
from axis_metrics import paired_interval, score
from axis_train import SPLIT, WIDTH, verified_data, results_root
from axis_weights import load_selection, model_dir
from debug_models import build
from debug_train import MANIFEST
from run import D, check, write

ROOT = results_root(50)
OUT = ROOT / "rollout"


def extend(model, x):
    first = model(x)
    second = model(first)
    return torch.cat((first, second[:, :20]), dim=1)


@torch.inference_mode()
def replay(names):
    rows, data, mu, sd, train, val = verified_data(50)
    OUT.mkdir(exist_ok=True, parents=True)
    for name in names:
        ck = load_selection(model_dir(30) / f"{name}.npz")
        cfg = ck["config"]
        check(cfg["source_manifest"] == MANIFEST and cfg["split_sha"] == SPLIT, "split")
        check(
            (cfg["i"], cfg["h"], cfg["train"], cfg["val"]) == (30, 30, 483455, 19633),
            "wrong selection",
        )
        check(
            name == cfg["name"]
            or (name == "reference" and cfg["name"] == "long30/w24"),
            "wrong model",
        )
        torch.testing.assert_close(ck["mean"], mu.cpu())
        torch.testing.assert_close(ck["sd"], sd.cpu())
        model = build(cfg["kind"], 30, 30, WIDTH[cfg["kind"]]).to(D).eval()
        model.load_state_dict(ck["model"])
        s = score(lambda x: extend(model, x), data, rows, train, val, horizon=50)
        s.update(epoch=ck["epoch"], kind=cfg["kind"], seed=cfg["seed"])
        write(OUT / (name + ".json"), s)
        print(name, s["mse"], s["lead_ranges"]["31-50"]["mse"], flush=True)


def compare():
    rows = []
    for path in sorted((ROOT / "diagnostics").glob("*.json")):
        if path.stem == "persistence":
            continue
        direct = read(path)
        rolled = read(OUT / path.name)
        check(direct["windows"] == rolled["windows"] == 17033, "different counts")
        check(
            (direct["kind"], direct["seed"]) == (rolled["kind"], rolled["seed"]),
            "model mismatch",
        )
        np.testing.assert_allclose(direct["persistence_mse"], rolled["persistence_mse"])
        interval = paired_interval(direct, rolled)
        row = dict(
            model=path.stem,
            **{
                f"ci_{k}": v
                for k, v in zip(("low", "high"), interval["bootstrap_position_95"])
            },
        )
        for lead in ("all", "1-30", "31-50"):
            a, b = [
                (r if lead == "all" else r["lead_ranges"][lead])["mse"]
                for r in (direct, rolled)
            ]
            row.update(
                {f"direct_{lead}": a, f"rolled_{lead}": b, f"gain_{lead}": 1 - a / b}
            )
        rows.append(row)
    with (ROOT / "direct_vs_rollout.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.names or not args.compare:
        replay(args.names or [p.stem for p in sorted(model_dir(30).glob("*.npz"))])
    if args.compare:
        compare()
