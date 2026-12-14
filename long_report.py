"""Validate, aggregate and compare direct tactile forecasts on identical windows."""

import argparse
import json
import numpy as np
import torch

import run
from debug_compare import summary, load_model
from long_eval import MANIFEST, select, experiment
from transformer_forecast import WEIGHTS, LONG_WEIGHTS, FIFTY_WEIGHTS
from tactile_transformer import TactileTransformer


def read(path):
    return json.loads(path.read_text())


def split_scores(result, horizon=30):
    scores = {}
    for key in ("persistence", "trained"):
        metrics = result[key]
        mse = np.array(metrics["normal_mse"]["lead"])
        run.check(
            mse.shape == (horizon,) and np.isfinite(mse).all(),
            "unexpected number of leads",
        )
        np.testing.assert_allclose(mse.mean(), metrics["mse"], rtol=2e-5)
        scores[key] = dict(
            all=mse.mean(),
            first10=mse[:10].mean(),
            middle10=mse[10:20].mean(),
            last10=mse[20:30].mean(),
            frame30=mse[29],
        )
        if horizon == 50:
            values = scores[key]
            values["frames11_20"] = values.pop("middle10")
            values["frames21_30"] = values.pop("last10")
            values.update(
                first30=mse[:30].mean(),
                frames31_40=mse[30:40].mean(),
                frames41_50=mse[40:].mean(),
                last20=mse[30:].mean(),
                frame50=mse[49],
            )
    scores["reduction"] = {
        k: 1 - v / scores["persistence"][k] for k, v in scores["trained"].items()
    }
    return dict(windows=result["windows"], **scores, **summary(result))


def aggregate(horizon=30):
    base, widths = experiment(horizon)
    cfg, decision = select(horizon)
    run.check(decision == read(base / "selection.json"), "inconsistent selection")
    folder = base / f"w{cfg['width']}"
    refit = read(folder / "refit/config.json")
    run.check(
        refit["width"] == cfg["width"]
        and refit["epochs"] == decision["winner"]["epoch"]
        and refit["windows"] == cfg["train"] + cfg["val"]
        and refit["manifest"] == MANIFEST,
        "wrong refit",
    )
    results = {}
    for w in widths:
        p = base / f"w{w}"
        results[f"val_w{w}"] = split_scores(read(p / "val.json"), horizon)
    for split in ["A", "B"]:
        results[split] = split_scores(
            read(folder / "refit" / (split + ".json")), horizon
        )
    for key, scores in results.items():
        print(key, scores["trained"], scores["reduction"], flush=True)
    run.write(base / "summary.json", results)
    return folder


def repeat_three(net, history):
    """Chain three forecasts with a rolling 30-frame context and no future readings."""
    predictions = []
    for _ in range(3):
        block = net(history)
        predictions.append(block)
        history = torch.cat((history[:, 10:], block), dim=1)
    return torch.cat(predictions, dim=1)


def extend_to_fifty(net, history):
    """Use the first 30 forecasts as the complete second input. Keep only 20 new leads."""
    first = net(history)
    return torch.cat((first, net(first)[:, :20]), dim=1)


def unpack(path):
    with np.load(path, allow_pickle=False) as z:
        model = TactileTransformer(
            horizon=z["readout.bias"].size, width=z["embed.bias"].size
        )
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in model.state_dict()})
        return (
            model.eval().to(run.D),
            torch.from_numpy(z["mean"]).to(run.D),
            torch.from_numpy(z["sd"]).to(run.D),
        )


@torch.inference_mode()
def verify_and_compare(folder, horizon=30):
    """Replay both checkpoints and check the normalisation for open-loop comparison."""
    base, widths = experiment(horizon)
    torch.set_num_threads(4)
    raw, rows, sha = run.load()
    run.check(sha == MANIFEST, "wrong manifest")
    results = {}
    for w in widths:
        p = base / f"w{w}"
        net, ck = load_model(p)
        idx = run.starts(rows, ["val"], 30, horizon)
        data = (raw - ck["mean"].float().to(run.D)) / ck["sd"].float().to(run.D)
        scores = run.evaluate(data, idx, 30, horizon, net.to(run.D))
        val = read(p / "val.json")
        np.testing.assert_allclose(
            scores["lead_mse"], val["trained"]["normal_mse"]["lead"], rtol=2e-4
        )
        print(run.D, "validation", w, scores["mse"], flush=True)
    if horizon == 30:
        previous, current, rollout, label = (
            WEIGHTS,
            LONG_WEIGHTS,
            repeat_three,
            "three_calls",
        )
    else:
        previous, current, rollout, label = (
            LONG_WEIGHTS,
            FIFTY_WEIGHTS,
            extend_to_fifty,
            "two_calls",
        )
    short, mu, sd = unpack(previous)
    direct, mu2, sd2 = unpack(current)
    torch.testing.assert_close(mu, mu2)
    torch.testing.assert_close(sd, sd2)
    data = (raw - mu) / sd
    for split in ("A", "B"):
        idx = run.starts(rows, [split], 30, horizon)
        held = read(folder / "refit" / (split + ".json"))
        run.check(len(idx) == held["windows"], "holdout mismatch")
        full = run.evaluate(data, idx, 30, horizon, direct)
        np.testing.assert_allclose(
            full["lead_mse"], held["trained"]["normal_mse"]["lead"], rtol=2e-4
        )
        rolled = run.evaluate(data, idx, 30, horizon, lambda x: rollout(short, x))
        comparison = {
            "windows": len(idx),
            "direct": full,
            label: rolled,
            "constant_velocity": run.evaluate(
                data, idx, 30, horizon, lambda x: run.velocity(x, horizon)
            ),
            "direct_reduction": 1 - full["mse"] / rolled["mse"],
        }
        print(split, "direct vs", label, full["mse"], rolled["mse"], flush=True)
        results[split] = comparison
    run.write(base / "rollout.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", choices=(30, 50), type=int, default=30)
    h = parser.parse_args().horizon
    verify_and_compare(aggregate(h), h)
