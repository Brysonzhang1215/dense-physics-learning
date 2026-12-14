"""Portable training-only selection weights for the 30→30 development study."""

import json
from pathlib import Path
import numpy as np
import torch
from debug_models import build

MODELS = Path(__file__).resolve().parent / "axis_results" / "models"


def export_checkpoint(source, name):
    ck = torch.load(source, weights_only=True, map_location="cpu")
    MODELS.mkdir(exist_ok=True, parents=True)
    out = MODELS / f"{name}.npz"
    np.savez_compressed(
        out,
        config=json.dumps(ck["config"], sort_keys=True),
        epoch=ck["epoch"],
        mean=ck["mean"].numpy(),
        sd=ck["sd"].numpy(),
        **{"param_" + k: v.numpy() for k, v in ck["model"].items()},
    )
    saved = load_selection(out)
    if saved["config"] != ck["config"] or saved["epoch"] != ck["epoch"]:
        raise ValueError("wrong checkpoint")
    for k, v in ck["model"].items():
        torch.testing.assert_close(saved["model"][k], v, rtol=0, atol=0)
    return out


def load_selection(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(
            epoch=int(f["epoch"]),
            config=json.loads(str(f["config"])),
            mean=torch.from_numpy(f["mean"]),
            sd=torch.from_numpy(f["sd"]),
            model={
                k[6:]: torch.from_numpy(f[k]) for k in f.files if k.startswith("param_")
            },
        )


def load_forecaster(name):
    """Predict 30 frames of 72 raw channels from exactly 30 observed frames."""
    ck = load_selection(MODELS / f"{name}.npz")
    cfg = ck["config"]
    net = build(cfg["kind"], 30, 30, cfg["width"]).eval()
    net.load_state_dict(ck["model"])
    mu, sd = ck["mean"].float(), ck["sd"].float()

    @torch.inference_mode()
    def predict(x):
        x = torch.as_tensor(x, dtype=torch.float32, device="cpu")
        if (
            x.ndim not in (2, 3)
            or x.shape[-2:] != (30, 72)
            or not x.numel()
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Expected finite (30,72) or (batch,30,72) observations")
        preds = net(((x - mu) / sd).reshape(-1, 30, 72)) * sd + mu
        return preds.reshape(x.shape).numpy()

    return predict
