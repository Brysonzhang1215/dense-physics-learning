"""Load a selected, single 1M Transformer and predict raw readings on CPU."""

from collections.abc import Mapping
from pathlib import Path

import torch

from axis_weights import load_selection
from grasp_context import features
from million_study import STUDY, model
from run import check
from transfer_train import read
from video_train import SEEDS, sha

ROOT = Path(__file__).resolve().parent / STUDY.root


def forecaster(seed=42):
    """Return predict(observed, grasp) for one window or a batch of windows.

    A grasp is a dictionary with object, x, y and angle. Supply a list of
    dictionaries for a batch. Inputs and outputs use raw sensor counts.
    """
    return load_forecaster(STUDY, seed)


def load_forecaster(study, seed):
    root = Path(__file__).resolve().parent / study.root
    check(seed in SEEDS, "use seed 42, 43 or 44")
    record = read(root / "frozen.json")
    recipe = record["selected_recipe"]
    check(recipe in study.recipes, "unknown recipe")
    name = f"{recipe}_{seed}"
    path = root / name / "selected.npz"
    expected = record["runs"][name]
    check(sha(path) == expected["sha256"], "selected checkpoint digest")
    ck = load_selection(path)
    cfg = ck["config"]
    check(
        ck["epoch"] == expected["step"]
        and cfg["experiment"] == name
        and cfg["recipe"] == study.recipes[recipe]
        and cfg["seed"] == seed
        and cfg["roles_sha256"] == record["split"]
        and (cfg["params"], cfg["width"], cfg["i"], cfg["h"])
        == (study.params, study.width, 30, 50),
        "unexpected selected checkpoint",
    )
    net = model(ck, "cpu")
    mu, sd = ck["mean"], ck["sd"]
    channels = net.channels
    check(mu.shape == sd.shape == (channels,), "checkpoint channel count")

    @torch.inference_mode()
    def predict(observed, grasp):
        x = torch.as_tensor(observed, dtype=torch.float32, device="cpu")
        check(
            x.ndim in (2, 3)
            and x.shape[-2:] == (30, channels)
            and x.numel()
            and torch.isfinite(x).all(),
            f"expected finite [30,{channels}] or [batch,30,{channels}] readings",
        )
        z = ((x - mu.float()) / sd.float()).reshape(-1, 30, channels)
        rows = [grasp] if isinstance(grasp, Mapping) else list(grasp)
        check(len(rows) == len(z), "need one grasp per window")
        try:
            ctx = torch.tensor([features(row) for row in rows], dtype=torch.float32)
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError(
                "need a known object and finite x, y, angle for each grasp"
            ) from err
        y = torch.cat(
            [net(a, b) for a, b in zip(z.split(128), ctx.split(128), strict=True)]
        )
        raw = y.double() * sd + mu
        check(torch.isfinite(raw).all(), "non-finite predictions")
        return (raw[0] if x.ndim == 2 else raw).numpy()

    return predict
