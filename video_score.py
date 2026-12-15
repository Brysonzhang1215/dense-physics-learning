"""Replay one selected model per seed on both fully disjoint evaluation conditions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run import D, batch, check, write
import material_axis as protocol
from video_examples import EXAMPLES, previous_ids, select, verify
from video_train import NAMES, ROOT, SPLIT, TOLERANCES, preflight, restore, sha

SCORES = ROOT / "scores"
PERSISTENCE = "persistence"
EXAMPLE_SHA = "7cd83484ccd814ba396ad552a41f741c183a6ce9f9341c4c7eaad74b978efa26"
CONDITIONS = ("positions", "tape")
LEAD = np.arange(1, 51)


def totals(errors):
    check(
        errors.shape[1:] == (50, 72) and torch.isfinite(errors).all(), "invalid errors"
    )
    # Both tolerances use exactly the same individual errors.
    abs_err = errors.abs()
    return (
        torch.stack(
            (
                errors.double().square().sum((0, 2)),
                *[(abs_err <= v).sum((0, 2)) for v in TOLERANCES],
            )
        )
        .cpu()
        .numpy()
    )


@torch.inference_mode()
def condition_scores(model, data, rows, condition, examples, ts, sd, mu, raw):
    selected = {
        (e["trial"], e["start_in_trial"]): e
        for e in examples
        if e["condition"] == condition
    }
    n = 0
    combined = np.zeros((3, 50))
    trials = []
    traces = {}
    times = []
    for row in rows:
        if row["split"] != condition:
            continue
        start = row["start"]
        m = row["n"] - 79
        check(m > 0 and (np.diff(ts[start : start + row["n"]]) > 0).all(), "timing")
        ids = torch.arange(start, start + m, device=data.device)
        x, y = batch(data, ids, 30, 50)
        origins = ids.cpu().numpy()[:, None] + 29
        times.append(ts[origins + LEAD] - ts[origins])
        pred = model(x) if model is not None else x[:, -1:].expand_as(y)
        check(pred.shape == y.shape, "forecast shape")
        stats = totals(pred - y)
        combined += stats
        n += m
        trials.append(
            dict(
                trial=row["id"],
                windows=m,
                sse=stats[0].sum(),
                sse50=stats[0, -1],
                hits005=int(stats[1].sum()),
                hits010=int(stats[2].sum()),
            )
        )
        for (trial, offset), e in selected.items():
            if trial != row["id"]:
                continue
            check(
                0 <= offset < m and start + offset == e["start"], "wrong display origin"
            )
            c = (e["taxel"] - 1) * 3
            ch = slice(c, c + 3)
            original = raw[e["start"] : e["start"] + 80, ch].astype(np.float64)
            forecast = (pred[offset, :, ch].double() * sd[ch] + mu[ch]).cpu().numpy()
            if model is None:
                np.testing.assert_allclose(
                    forecast, original[29:30].repeat(50, axis=0), atol=0.01
                )
                forecast = original[29:30].repeat(50, axis=0)
            traces[e["id"]] = {"forecast": forecast.tolist()}
            if model is None:
                traces[e["id"]]["actual"] = original.tolist()
    check(len(selected) == len(traces), "unmatched display window")
    check(
        (len(trials), n)
        == (protocol.COUNTS[condition][0], protocol.COUNTS[condition][2]),
        "test coverage",
    )
    medians = np.median(np.concatenate(times), axis=0)
    check((np.diff(medians) > 0).all(), "lead timing")
    return dict(
        windows=n,
        median_ms=medians.tolist(),
        sse=combined[0].tolist(),
        hits005=combined[1].astype(int).tolist(),
        hits010=combined[2].astype(int).tolist(),
        trials=trials,
        traces=traces,
    )


def score(names):
    check(D == "cpu", "use CUDA_VISIBLE_DEVICES='' for CPU replay")
    check(sha(EXAMPLES) == EXAMPLE_SHA, "example selection file changed")
    rows, meta, data, mu, sd, _, val = preflight()
    ts_path = Path("data/ms.npy")
    check(sha(ts_path) == protocol.TIME_SHA, "timestamps changed")
    ts = np.load(ts_path).astype(np.float64)
    raw = np.load("data/raw.npy", mmap_mode="r")
    examples = json.loads(EXAMPLES.read_text())
    verify(examples, select(rows, data, previous_ids()))
    SCORES.mkdir(parents=True, exist_ok=True)
    for name in names:
        net, info = (
            (None, dict(name=PERSISTENCE))
            if name == PERSISTENCE
            else restore(name, meta, data, mu, sd, val)
        )
        out = dict(
            checkpoint=info,
            split=SPLIT,
            tolerances_sd=TOLERANCES,
            examples_sha256=EXAMPLE_SHA,
            torch=str(torch.__version__),
        )
        for c in CONDITIONS:
            out[c] = condition_scores(
                net,
                data,
                rows,
                c,
                examples if name.endswith("_42") or net is None else [],
                ts,
                sd,
                mu,
                raw,
            )
            print(
                name,
                c,
                out[c]["windows"],
                sum(out[c]["sse"]) / (out[c]["windows"] * 50 * 72),
                flush=True,
            )
        write(SCORES / (name + ".json"), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=(PERSISTENCE, *NAMES))
    score(parser.parse_args().names)
