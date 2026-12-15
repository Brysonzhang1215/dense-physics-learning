"""Sensitivity of the saved full validation scores to the channel scales."""

from axis_eval import read
from axis_train import WINDOWS, results_root, verified_data
from run import check, write
import numpy as np
import torch


def summarize(rows, data, sd, scores):
    # Taxel 12 and Y were highest on the original model. Never re-rank checkpoints.
    c = 3 * (12 - 1) + 1
    result = dict(
        taxel=12,
        axis="Y",
        zero_based_index=c,
        training_sd=float(sd[c]),
        training_sd_median=float(sd.median()),
        lowest_training_sd_index=int(sd.argmin()),
    )
    groups = {
        "training": [],
        "remaining_validation": [],
        "validation_pringles_0_45": [],
    }
    for r in rows:
        key = "training"
        if r["split"] == "val":
            key = (
                "validation_pringles_0_45"
                if (r["object"], r["x"], r["y"]) == ("pringlesCan", 0, 45)
                else "remaining_validation"
            )
        groups[key].append(data[r["start"] : r["start"] + r["n"], c].double())
    for key, samples in groups.items():
        y = torch.cat(samples)
        d = torch.cat([v.diff() for v in samples]).abs()
        result[key] = dict(
            frames=y.numel(),
            min=float(y.min()),
            max=float(y.max()),
            sd=float(y.std(unbiased=False)),
            p99_abs_diff=float(d.quantile(0.99)),
            max_abs_diff=float(d.max()),
        )
    check(len(groups["validation_pringles_0_45"]) == 10, "validation group")
    models = {}
    for name, s in scores.items():
        mse = np.asarray(s["channel_mse"])
        np.testing.assert_allclose(mse.mean(), s["mse"])
        raw = mse * sd.cpu().numpy() ** 2
        models[name] = dict(
            top_channel=int(mse.argmax()),
            mse_12Y=mse[c],
            share_12Y=mse[c] / mse.sum(),
            without_12Y=np.delete(mse, c).mean(),
            raw_rmse=np.sqrt(raw.mean()),
            raw_share_12Y=raw[c] / raw.sum(),
        )
    result["scores"] = models
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, choices=WINDOWS, default=30)
    h = parser.parse_args().horizon
    ROOT = results_root(h)
    rows, data, mu, sd, *_ = verified_data(h)
    scores = {p.stem: read(p) for p in sorted((ROOT / "diagnostics").glob("*.json"))}
    write(ROOT / "channels.json", summarize(rows, data, sd, scores))
