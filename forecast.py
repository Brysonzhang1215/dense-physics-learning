"""Predict raw 72-channel readings with the refitted DENSE temporal networks.

For example, forecast("B", past) accepts a float array of shape [30, 72]
or [N, 30, 72]. Each history must belong to one grasp. No GPU required.
"""

from pathlib import Path

import numpy as np

SIZES = {"A": (50, 25), "B": (30, 10)}
MODELS = Path(__file__).resolve().parent / "models"


def forecast(key, past):
    i, h = SIZES[key]
    past = np.asarray(past, dtype=np.float32)
    if (
        past.ndim not in (2, 3)
        or past.shape[-2:] != (i, 72)
        or not np.isfinite(past).all()
    ):
        raise ValueError(
            f"Expected finite raw readings in [...,{i},72] taxel-major XYZ order"
        )
    with np.load(MODELS / f"shared_{key}.npz", allow_pickle=False) as p:
        w = {k: p[k] for k in p.files}
    x = (past - w["mean"]) / w["sd"]
    d = np.diff(x, axis=-2).swapaxes(-2, -1)
    scale = np.sqrt((d * d).mean(-1, keepdims=True) + 1.0e-6)
    z = d / scale
    for j in (0, 2, 4):
        z = z @ w[f"correction.{j}.weight"].T + w[f"correction.{j}.bias"]
        if j != 4:
            z = z / (1 + np.exp(-np.clip(z, -80, 80)))
    change = d @ w["linear.weight"].T + scale * z
    y = x[..., -1:, :] + change.swapaxes(-2, -1)
    assert y.shape[-2:] == (h, 72)
    return y * w["sd"] + w["mean"]


def export():
    import torch

    MODELS.mkdir(exist_ok=True)
    for k, (i, h) in SIZES.items():
        folder = Path("debug_results") / f"shared_{k}" / "refit"
        ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
        assert (
            ck["epoch"] == 19
            and ck["config"]["context"] == i
            and ck["config"]["horizon"] == h
        )
        weights = {key: v.numpy() for key, v in ck["model"].items()}
        np.savez_compressed(
            MODELS / f"shared_{k}.npz",
            mean=ck["mean"].float().numpy(),
            sd=ck["sd"].float().numpy(),
            **weights,
        )
        raw = np.load("data/raw.npy", mmap_mode="r")
        for label in "AB":
            with np.load(folder / (label + ".npz")) as example:
                starts = example["start"]
                hist = raw[starts[:, None] - np.arange(i, 0, -1)]
                pred = forecast(k, hist)
                err = abs(pred - example["trained"]).max()
                print(k, label, len(starts), err, flush=True)
                np.testing.assert_allclose(pred, example["trained"], atol=0.01, rtol=0)


if __name__ == "__main__":
    export()
