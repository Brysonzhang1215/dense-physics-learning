"""Validation-only ridge tuning, grouped diagnostics and matched evaluation."""

import sys
import numpy as np
import torch
from run import (
    CONFIG,
    ROOT,
    D,
    load,
    scale,
    starts,
    Model,
    batch,
    check,
    write,
    persistence,
    velocity,
    evaluate,
)


def ridge(data, idx, i, h):
    p = i * 72 + 1
    gram = torch.zeros(p, p, dtype=torch.float64, device=D)
    cross = gram[:, : h * 72].clone()
    for ids in idx.split(4096):
        x, y = batch(data, ids, i, h)
        a = torch.cat([x.flatten(1), x.new_ones(len(x), 1)], 1).double()
        gram.addmm_(a.T, a)
        cross.addmm_(a.T, y.flatten(1).double())

    def fit(alpha):
        mat = gram.clone()
        mat.diagonal()[:-1].add_(alpha)
        w = torch.cholesky_solve(cross, torch.linalg.cholesky(mat)).float()
        return lambda x: (x.flatten(1) @ w[:-1] + w[-1]).view(-1, h, 72)

    return fit


def change(x, y):
    return (y - x[:, -1:]).square().mean((1, 2))


def threshold(data, idx, i, h):
    return (
        torch.cat([change(*batch(data, b, i, h)) for b in idx.split(2048)])
        .median()
        .item()
    )


def report(folder, label, rows, data, idx, i, h, sd, mu, models, cut):
    result = {"threshold": cut, "windows": len(idx)}
    ends = np.array([r["start"] + r["n"] for r in rows])
    trial = np.searchsorted(ends, idx.cpu().numpy(), side="right")
    unique, counts = np.unique(trial, return_counts=True)
    objects = np.array([rows[t]["object"] for t in unique])
    example = {}
    for name, fn in models.items():
        metrics = []
        sums = torch.zeros(2, h, 3, device=D, dtype=torch.float64)
        raw = sums.clone()
        moments = torch.zeros(4, device=D, dtype=torch.float64)
        for b in idx.split(1024):
            x, y = batch(data, b, i, h)
            p = fn(x)
            check(y.shape == p.shape and torch.isfinite(p).all(), "forecast error")
            err = p - y
            for e, acc in [(err, sums), (err * sd.float(), raw)]:
                e = e.reshape(-1, h, 24, 3)
                acc += torch.stack([e.square().sum((0, 2)), e.abs().sum((0, 2))])
            moments += torch.stack(
                [p.sum(), p.square().sum(), y.sum(), y.square().sum()]
            )
            metrics.append(
                torch.stack(
                    [
                        err.square().mean((1, 2)),
                        err.abs().mean((1, 2)),
                        change(x, y),
                        (
                            err.square().mean((1, 2))
                            if h == 10
                            else err[:, 10:].square().mean((1, 2))
                        ),
                    ],
                    1,
                )
            )
            if name not in example:
                n = min(int(counts[0]), len(p))
                example[name] = (p[:n] * sd.float() + mu.float()).cpu().numpy()
                example["start"] = b[:n].cpu().numpy() + i
                example["target"] = (y[:n] * sd.float() + mu.float()).cpu().numpy()
        tab = torch.cat(metrics).cpu().double().numpy()
        low = tab[:, 2] <= cut
        per = np.add.reduceat(tab[:, 0], np.cumsum(counts) - counts) / counts
        by = {o: per[objects == o].mean() for o in set(objects)}
        mean, sq, ym, ysq = (moments / (len(idx) * h * 72)).tolist()
        d = dict(
            mse=tab[:, 0].mean(),
            mae=tab[:, 1].mean(),
            low_mse=tab[low, 0].mean() if low.any() else None,
            high_mse=tab[~low, 0].mean() if (~low).any() else None,
            low_count=int(low.sum()),
            trial_mse=per.mean(),
            object_trial_mse=by,
            trial_errors={rows[t]["id"]: v for t, v in zip(unique, per)},
            prediction_var=sq - mean**2,
            target_var=ysq - ym**2,
        )
        if h > 10:
            d[f"lead11_{h}_mse"] = tab[:, 3].mean()
        for prefix, acc in [("normal", sums), ("raw", raw)]:
            for key, z in zip(["mse", "mae"], (acc / (len(idx) * 24)).cpu().numpy()):
                d[prefix + "_" + key] = dict(
                    mean=z.mean(), xyz=z.mean(0).tolist(), lead=z.mean(1).tolist()
                )
        if name != "persistence" and result["persistence"]["mse"]:
            d["skill"] = 1 - d["mse"] / result["persistence"]["mse"]
        result[name] = d
        print(folder, label, name, d["mse"], flush=True)
    np.savez_compressed(folder / (label + ".npz"), **example)
    write(folder / (label + ".json"), result)


@torch.no_grad()
def main(key, outer):
    raw, rows, sha = load()
    folder = ROOT / key
    i, h = CONFIG[key]
    split = ["train", "val"] if outer else ["train"]
    data, mu, sd = scale(raw, rows, split)
    idx = starts(rows, split, i, h)
    fit = ridge(data, idx, i, h)
    if not outer:
        val = starts(rows, ["val"], i, h)
        scores = {a: evaluate(data, val, i, h, fit(a))["mse"] for a in (1, 100, 10000)}
        alpha = min(scores, key=scores.get)
        write(folder / "ridge.json", dict(validation=scores, alpha=alpha))
    else:
        import json

        alpha = json.loads((folder / "ridge.json").read_text())["alpha"]
    models = {
        "persistence": lambda x: persistence(x, h),
        "velocity": lambda x: velocity(x, h),
        "ridge": fit(alpha),
    }
    for kind in ["gru", "mlp"]:
        state = torch.load(
            folder / (kind + ("_final.pt" if outer else "_inner.pt")),
            weights_only=True,
            map_location=D,
        )
        check(
            state["config"]["manifest"] == sha
            and torch.equal(mu, state["mean"])
            and torch.equal(sd, state["sd"]),
            "split mismatch",
        )
        m = Model(h, kind == "mlp").to(D)
        m.load_state_dict(state["model"])
        m.eval()
        models[kind] = m
    cut = threshold(data, idx, i, h)
    common = threshold(data, starts(rows, split, 50, 25) + 50 - i, i, 10)
    for s in ["A", "B"] if outer else ["val"]:
        report(
            folder, s, rows, data, starts(rows, [s], i, h), i, h, sd, mu, models, cut
        )
        report(
            folder,
            s + "_common",
            rows,
            data,
            starts(rows, [s], 50, 25) + 50 - i,
            i,
            10,
            sd,
            mu,
            {k: lambda x, f=f: f(x)[:, :10] for k, f in models.items()},
            common,
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] == "outer")
