"""Use the validation-selected 30→50 Channel Transformer in raw sensor units."""

import torch
from axis_weights import load_selection
from run import check
from transfer_model import build
from transfer_train import ROOT, SEEDS, folder, read, sha


def forecaster(seed=42):
    """Load the chosen seed once, then call with [30,72] or [batch,30,72] readings."""
    check(seed in SEEDS, "use seed 42, 43 or 44")
    frozen = read(ROOT / "frozen.json")
    kind = frozen["primary"]
    chosen = next(r for r in frozen["runs"] if r["kind"] == kind and r["seed"] == seed)
    path = folder(kind, seed) / "selected.npz"
    check(sha(path) == chosen["sha256"], "checkpoint hash")
    state = load_selection(path)
    check(state["epoch"] == chosen["step"], "wrong step")
    net = build(kind).eval()
    net.load_state_dict(state["model"])
    mu, sd = state["mean"].float(), state["sd"].float()

    @torch.inference_mode()
    def predict(observed):
        x = torch.as_tensor(observed, dtype=torch.float32, device="cpu")
        if (
            x.ndim not in (2, 3)
            or x.shape[-2:] != (30, 72)
            or not x.numel()
            or not torch.isfinite(x).all()
        ):
            raise ValueError("expected finite [30,72] or [batch,30,72] readings")
        z = ((x - mu) / sd).reshape(-1, 30, 72)
        y = torch.cat([net(b) for b in z.split(256)]) * sd + mu
        return y[0].numpy() if x.ndim == 2 else y.numpy()

    return predict
