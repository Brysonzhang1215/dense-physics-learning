"""Run the refitted Transformer on raw measurements, or export it from a trusted local checkpoint."""

from pathlib import Path
import numpy as np
import torch
from tactile_transformer import TactileTransformer

WEIGHTS = Path(__file__).resolve().parent / "models" / "transformer_B.npz"


def load_forecaster(path=WEIGHTS):
    model = TactileTransformer()
    with np.load(path, allow_pickle=False) as p:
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
        return y.reshape(*x.shape[:-2], 10, 72).numpy()

    return forecast


def export():
    folder = Path("debug_results/attention/refit")
    ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    cfg = ck["config"]
    assert (
        cfg["kind"],
        cfg["context"],
        cfg["horizon"],
        cfg["width"],
        cfg["epochs"],
    ) == ("transformer", 30, 10, 24, ck["epoch"])
    WEIGHTS.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        WEIGHTS,
        mean=ck["mean"].float().numpy(),
        sd=ck["sd"].float().numpy(),
        **{k: v.numpy() for k, v in ck["model"].items()}
    )
    forecast = load_forecaster()
    raw = np.load("data/raw.npy", mmap_mode="r")
    for name in ["A", "B"]:
        with np.load(folder / (name + ".npz")) as example:
            x = raw[example["start"][:, None] - np.arange(30, 0, -1)]
            pred = forecast(x)
            np.testing.assert_allclose(pred, example["trained"], rtol=0, atol=0.1)
            np.testing.assert_allclose(forecast(x[0]), pred[0], rtol=0, atol=0.1)
            print(name, len(x), np.abs(pred - example["trained"]).max())


if __name__ == "__main__":
    export()
