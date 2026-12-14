"""Run the refitted Transformer on raw measurements, or export it from a trusted local checkpoint."""

import argparse
from pathlib import Path
import numpy as np
import torch
from tactile_transformer import TactileTransformer

WEIGHTS = Path(__file__).resolve().parent / "models" / "transformer_B.npz"
LONG_WEIGHTS = WEIGHTS.with_name("transformer_30x30.npz")
FIFTY_WEIGHTS = WEIGHTS.with_name("transformer_30x50.npz")


def load_forecaster(path=WEIGHTS):
    with np.load(path, allow_pickle=False) as p:
        horizon = p["readout.bias"].size
        width = p["embed.bias"].size
        if horizon not in (10, 30, 50) or width not in (24, 48):
            raise ValueError("Unsupported model dimensions")
        model = TactileTransformer(horizon=horizon, width=width)
        model.load_state_dict({k: torch.from_numpy(p[k]) for k in model.state_dict()})
        mu = torch.from_numpy(p["mean"])
        sd = torch.from_numpy(p["sd"])
    model.eval()

    @torch.inference_mode()
    def forecast(history):
        x = torch.as_tensor(history, dtype=torch.float32, device="cpu")
        if (
            x.ndim not in (2, 3)
            or x.shape[-2:] != (30, 72)
            or not x.numel()
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Expected finite [30,72] or [batch,30,72] raw XYZ samples")
        y = model(((x - mu) / sd).reshape(-1, 30, 72)) * sd + mu
        return y.reshape(*x.shape[:-2], horizon, 72).numpy()

    return forecast


def export(horizon=10):
    if horizon in (30, 50):
        from long_eval import experiment, select
        import json

        base, _ = experiment(horizon)
        _, decision = select(horizon)
        if decision != json.loads((base / "selection.json").read_text()):
            raise ValueError("Selection mismatch")
        chosen = decision["winner"]
        width = chosen["width"]
        folder = base / f"w{width}" / "refit"
        weights = LONG_WEIGHTS if horizon == 30 else FIFTY_WEIGHTS
    elif horizon == 10:
        width = 24
        folder = Path("debug_results/attention/refit")
        weights = WEIGHTS
    else:
        raise ValueError("Unsupported horizon")
    ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    cfg = ck["config"]
    if (
        cfg["kind"],
        cfg["context"],
        cfg["horizon"],
        cfg["width"],
        cfg["epochs"],
    ) != ("transformer", 30, horizon, width, ck["epoch"]):
        raise ValueError("Wrong model configuration")
    if horizon in (30, 50) and ck["epoch"] != chosen["epoch"]:
        raise ValueError("Wrong selected epoch")
    weights.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        weights,
        mean=ck["mean"].float().numpy(),
        sd=ck["sd"].float().numpy(),
        **{k: v.numpy() for k, v in ck["model"].items()},
    )
    forecast = load_forecaster(weights)
    raw = np.load("data/raw.npy", mmap_mode="r")
    for name in ["A", "B"]:
        with np.load(folder / (name + ".npz")) as example:
            x = raw[example["start"][:, None] - np.arange(30, 0, -1)]
            pred = forecast(x)
            np.testing.assert_allclose(pred, example["trained"], rtol=0, atol=0.1)
            np.testing.assert_allclose(forecast(x[0]), pred[0], rtol=0, atol=0.1)
            print(name, len(x), np.abs(pred - example["trained"]).max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, choices=(10, 30, 50), default=10)
    export(parser.parse_args().horizon)
