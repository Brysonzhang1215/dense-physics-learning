"""Quantify what went wrong on the original training and inner validation sets."""

import json
from pathlib import Path

import numpy as np
import torch

import run


def trace_stats(data, rows, split):
    total = 0
    within = 0
    frames = 0
    for r in rows:
        if r["split"] != split:
            continue
        x = data[r["start"] : r["start"] + r["n"]].double()
        total += x.square().sum()
        within += (x - x.mean(0)).square().sum()
        frames += len(x)
    return dict(
        energy=float(total / (frames * 72)),
        within=float(within / total),
        between=float(1 - within / total),
    )


@torch.no_grad()
def original(k, raw, rows, sha):
    i, h = run.CONFIG[k]
    ck = torch.load(
        Path("results") / k / "gru_inner.pt", map_location="cpu", weights_only=True
    )
    assert ck["config"]["manifest"] == sha
    model = run.Model(h)
    model.load_state_dict(ck["model"])
    model.eval()
    mean = ck["mean"].float()
    scale = ck["sd"].float()
    original = json.loads((Path("results") / k / "val.json").read_text())
    per_trial = []
    for row in rows:
        if row["split"] != "val":
            continue
        s = row["start"]
        x = (raw[s : s + row["n"]] - mean) / scale
        # Independent of the training batch/indexing and aggregation code.
        blocks = x.unfold(0, i + h, 1).transpose(1, 2).contiguous()
        history, future = blocks[:, :i], blocks[:, i:]
        pred = model(history)
        err = (pred - future).double()
        baseline = history[:, -1:] - future
        mse = err.square().mean().item()
        saved = original["gru"]["trial_errors"][row["id"]]
        per_trial.append(
            [
                len(err),
                mse,
                err.mean((0, 1)).square().mean().item(),
                baseline.double().square().mean().item(),
                saved,
            ]
        )
    n, mse, offset, persistence, saved = np.array(per_trial).T
    weighted = lambda x: np.average(x, weights=n)
    np.testing.assert_allclose(weighted(mse), original["gru"]["mse"], rtol=0.001)
    return dict(
        max_abs_trial_difference=float(abs(mse - saved).max()),
        max_relative_trial_difference=float((abs(mse - saved) / saved).max()),
        gru_mse=weighted(mse),
        persistence_mse=weighted(persistence),
        fraction_gru_error_from_trial_channel_bias=weighted(offset) / weighted(mse),
        persistence_top10_trial_error_share=np.sort(n * persistence)[-10:].sum()
        / (n @ persistence),
        gru_better_trials=int((mse < persistence).sum()),
        validation_trials=len(n),
    )


def main():
    torch.set_num_threads(3)
    raw, rows, sha = run.load()
    data, _, _ = run.scale(raw, rows, ["train"])
    report = {s: trace_stats(data, rows, s) for s in ["train", "val"]}
    for k in run.CONFIG:
        report[k] = original(k, raw.cpu(), rows, sha)
    print(json.dumps(report, indent=2))
    run.write(Path("debug_results/diagnosis.json"), report)


if __name__ == "__main__":
    main()
