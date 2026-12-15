"""Replay selected validation checkpoints and measure inference-only controls."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from axis_weights import model_dir, export_checkpoint, load_selection
from axis_metrics import score, score_epoch
from axis_train import SPLIT, WIDTH, WINDOWS, results_root, verified_data
from debug_models import build
from debug_train import MANIFEST
from run import D, batch, check, persistence, write


class RolloutStats:
    """Per-lead diagnostics on T5's unforced validation rollouts."""

    def __init__(self):
        self.states = []
        self.change = []

    def observe_states(self, module, inputs, output):
        h, _ = output
        self.states.append(h.abs().amax((1, 2)))

    def observe_forecast(self, module, inputs, prediction):
        change = prediction - inputs[0][:, -1:]
        self.change.append(
            torch.stack(
                (
                    change.abs().amax((0, 2)),
                    change.square().sum((0, 2), dtype=torch.float64),
                )
            )
        )

    def summary(self, windows, horizon=30):
        states = torch.stack(self.states).amax(0)
        check(states.shape == (horizon,) and (states <= 1.00001).all(), "unstable GRU")
        values = torch.stack(self.change)
        check(torch.isfinite(values).all(), "unstable predictions")
        return dict(
            max_abs_hidden=states.tolist(),
            max_abs_change=values[:, 0].amax(0).tolist(),
            rms_change=(values[:, 1].sum(0) / (windows * 72)).sqrt().tolist(),
        )


def read(p):
    return json.loads(p.read_text())


def curve(folder):
    return [json.loads(s) for s in (folder / "curve.jsonl").read_text().splitlines()]


def restore(folder, mu, sd, name, *, export=False, horizon=30):
    cfg = read(folder / "config.json")
    train_size, val_size = WINDOWS[horizon]
    path = model_dir(horizon) / f"{name}.npz"
    if export and (folder / "best.pt").is_file():
        path = export_checkpoint(folder / "best.pt", name, horizon)
    ck = load_selection(path)
    check(
        ck["config"] == cfg
        and cfg["source_manifest"] == MANIFEST
        and cfg["split_sha"] == SPLIT,
        "manifest or settings",
    )
    check(
        (
            cfg["i"],
            cfg["h"],
            cfg["lr"],
            cfg["batch"],
            cfg["width"],
            cfg["train"],
            cfg["val"],
        )
        == (30, horizon, 0.001, 256, WIDTH[cfg["kind"]], train_size, val_size),
        "configuration",
    )
    torch.testing.assert_close(ck["mean"], mu.cpu())
    torch.testing.assert_close(ck["sd"], sd.cpu())
    history = curve(folder)
    best = min(history, key=lambda r: r["val"]["mse"])
    check(
        best["epoch"] == ck["epoch"] == history[-1]["best_epoch"]
        and (history[-1]["epoch"] == 30 or history[-1]["epoch"] - ck["epoch"] == 10),
        "incomplete selection",
    )
    check(
        all(
            r["epoch"] == i
            and r["step"] == ((train_size + 255) // 256) * i
            and r["examples"] == (train_size if i else 0)
            for i, r in enumerate(history)
        ),
        "update or coverage mismatch",
    )
    net = build(cfg["kind"], 30, horizon, cfg["width"])
    net.load_state_dict(ck["model"])
    return net.eval().to(D), best, cfg


def origins(rows, data, horizon=30):
    # One window per spatial group: highest *past* motion in its first validation trial.
    seen = set()
    selected = []
    for r in rows:
        if r["split"] != "val":
            continue
        group = (
            "wood" if r["object"].startswith("wood") else r["object"],
            r["x"],
            r["y"],
        )
        if group in seen:
            continue
        seen.add(group)
        ids = torch.arange(r["start"], r["start"] + r["n"] - 29 - horizon, device=D)
        past, _ = batch(data, ids, 30, horizon)
        power = past.diff(dim=1).square().mean(1)
        i = power.mean(-1).argmax()
        selected.append((r["id"], int(ids[i]), int(power[i].argmax())))
    return selected


@torch.inference_mode()
def inspect(names, horizon=30):
    parent = results_root(horizon)
    rows, data, mu, sd, train, val = verified_data(horizon)
    root = parent / "diagnostics"
    root.mkdir(exist_ok=True, parents=True)
    selected = origins(rows, data, horizon)
    ids = torch.tensor([s for _, s, _ in selected], device=D)
    x, y = batch(data, ids, 30, horizon)

    def traces(pred):
        return [
            dict(
                trial=k,
                start=s,
                channel=c,
                past=x[i, :, c].tolist(),
                actual=y[i, :, c].tolist(),
                prediction=pred[i, :, c].tolist(),
            )
            for i, (k, s, c) in enumerate(selected)
        ]

    if not (root / "persistence.json").exists() or "channel_mse" not in read(
        root / "persistence.json"
    ):
        write(
            root / "persistence.json",
            score(lambda z: persistence(z, horizon), data, rows, train, val, horizon),
        )
    for name in names:
        folder = (
            Path("reference" if horizon == 30 else "reference50")
            if name == "reference"
            else parent / name
        )
        if name == "reference" and not folder.exists():
            folder = Path(f"debug_results/long{horizon}/w24")
        net, best, cfg = restore(folder, mu, sd, name, export=True, horizon=horizon)
        check(name == "reference" or name == cfg["name"], "run ID")
        if cfg["kind"] == "t5":
            monitor = RolloutStats()
            hidden = net.readout.transition.register_forward_hook(
                monitor.observe_states
            )
            output = net.register_forward_hook(monitor.observe_forecast)
        result = score(net, data, rows, train, val, horizon)
        if cfg["kind"] == "t5":
            hidden.remove()
            output.remove()
            result["rollout"] = monitor.summary(len(val), horizon)
        np.testing.assert_allclose(
            result["lead_mse"], best["val"]["lead_mse"], rtol=2e-4
        )
        result.update(
            epoch=best["epoch"],
            params=cfg["params"],
            seed=cfg["seed"],
            kind=cfg["kind"],
        )
        result["examples"] = traces(net(x))
        controls = {}
        for feature, kinds, kw in [
            ("disable_mixing", ("t1", "t13", "t2"), {"use_mixing": False}),
            ("disable_state", ("t3", "t13"), {"use_state": False}),
            ("disable_both", ("t13",), {"use_mixing": False, "use_state": False}),
        ]:
            if cfg["kind"] in kinds:
                controls[feature] = score_epoch(
                    lambda z: net(z, **kw),
                    data,
                    train,
                    val,
                    result["thresholds"],
                    horizon,
                )
        result["controls"] = controls
        write(root / (name + ".json"), result)
        print(
            name,
            result["epoch"],
            result["mse"],
            result["skill"],
            {k: v["mse"] for k, v in controls.items()},
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--horizon", type=int, choices=WINDOWS, default=30)
    args = parser.parse_args()
    inspect(args.names, args.horizon)
