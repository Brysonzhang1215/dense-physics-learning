"""Matched FP32 training and verification for the five-object joint attention study."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import debug_train as trainer
import material_axis as protocol
from axis_train import args_for
from axis_weights import load_selection
from debug_models import build
from run import D, batch, check, diagnostic, evaluate, persistence, write
from video_model import VideoTransformer

ROOT = Path("video_results")
ORIGINAL = Path("material_axis_results")
SPLIT = "87d20d405a3ed0639bd52658a077d70dc4f1c729b406a23a0181098a7690788c"
PRIOR_SHA = "55babf2925f626cc489beeeb9afc15d9cbb18d686ec6a6b13cf5f441e1ab03ea"
PARAMS = {"t13": 16356, "video": 129344}
SEEDS = (42, 43, 44)
NAMES = tuple(f"{kind}_{seed}" for seed in SEEDS for kind in PARAMS)
JOBS = ("video_42", "t13_43", "video_43", "t13_44", "video_44")
TOLERANCES = (0.05, 0.10)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def network(kind):
    check(kind in PARAMS, "unknown architecture")
    net = VideoTransformer() if kind == "video" else build("t13", 30, 50, 24)
    check(
        sum(p.numel() for p in net.parameters() if p.requires_grad) == PARAMS[kind],
        "size",
    )
    return net.to(D)


def settings(meta, name):
    check(name in NAMES and meta["roles_sha256"] == SPLIT, "split or run mismatch")
    kind, s = name.split("_")
    cfg = dict(
        meta,
        kind=kind,
        seed=int(s),
        width=64 if kind == "video" else 24,
        params=PARAMS[kind],
    )
    if name != "t13_42":
        cfg.pop("tolerance_sd")
        cfg.update(tolerances_sd=list(TOLERANCES), precision="float32")
    return cfg


def preflight():
    rows, meta, data, mu, sd, train, val = protocol.preflight()
    check(meta["roles_sha256"] == SPLIT, "changed roles")
    check(
        meta["i"] == 30
        and meta["h"] == 50
        and meta["epochs"] == 30
        and meta["patience"] == 10,
        "changed budget",
    )
    for role, idx in (("train", train), ("val", val)):
        ends = np.concatenate(
            [
                np.arange(r["start"] + 79, r["start"] + r["n"])
                for r in rows
                if r["split"] == role
            ]
        )
        np.testing.assert_array_equal(idx.cpu().numpy() + 79, ends)
    return rows, meta, data, mu, sd, train, val


def paths(name):
    if name == "t13_42":
        return ORIGINAL / "fit", ORIGINAL / "material_t13.npz"
    folder = ROOT / name
    return folder, folder / "selected.npz"


def history(name):
    folder, _ = paths(name)
    return [json.loads(s) for s in (folder / "curve.jsonl").read_text().splitlines()]


def save(path, net, cfg, epoch, mu, sd):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        config=json.dumps(cfg, sort_keys=True),
        epoch=epoch,
        mean=mu.cpu().numpy(),
        sd=sd.cpu().numpy(),
        **{"param_" + k: v.cpu().numpy() for k, v in net.state_dict().items()},
    )
    tmp.replace(path)


def verify_history(curve, epoch, cfg):
    check(
        len(curve) > 1 and [r["epoch"] for r in curve] == list(range(len(curve))),
        "epoch sequence",
    )
    check(
        all(
            np.isfinite(r["val"]["mse"]) and np.isfinite(r["train"]["mse"])
            for r in curve
        ),
        "non-finite loss",
    )
    best = 0
    n = cfg["counts"]["train"]["windows"]
    updates = (n + cfg["batch"] - 1) // cfg["batch"]
    for i, r in enumerate(curve[1:], 1):
        if not best or r["val"]["mse"] < curve[best]["val"]["mse"]:
            best = i
        check(
            r["examples"] == n and r["step"] == i * updates and r["updates"] == updates,
            "partial epoch",
        )
        check(r["best_epoch"] == best, "selection")
        check(i - best < cfg["patience"] or i == len(curve) - 1, "continued after stop")
    check(
        best == epoch and len(curve) - 1 == min(cfg["epochs"], best + cfg["patience"]),
        "wrong checkpoint or stopping time",
    )


@torch.inference_mode()
def restore(name, meta, data, mu, sd, val):
    folder, path = paths(name)
    if name == "t13_42":
        check(sha(path) == PRIOR_SHA, "original weights changed")
    ck = load_selection(path)
    cfg = ck["config"]
    check(cfg == json.loads((folder / "config.json").read_text()), "saved config")
    for k, v in settings(meta, name).items():
        check(cfg[k] == v, "mismatch: " + k)
    curve = history(name)
    verify_history(curve, ck["epoch"], cfg)
    torch.testing.assert_close(ck["mean"], mu.cpu())
    torch.testing.assert_close(ck["sd"], sd.cpu())
    net = network(cfg["kind"]).eval()
    net.load_state_dict(ck["model"])
    replay = evaluate(data, val, 30, 50, net)
    chosen = curve[ck["epoch"]]["val"]
    np.testing.assert_allclose(replay["lead_mse"], chosen["lead_mse"], rtol=2e-4)
    return net, dict(
        name=name,
        epoch=ck["epoch"],
        sha256=sha(path),
        params=cfg["params"],
        epochs=len(curve) - 1,
        validation_mse=replay["mse"],
        validation_log_mse=chosen["mse"],
        max_abs_lead_difference=float(
            np.max(np.abs(np.subtract(replay["lead_mse"], chosen["lead_mse"])))
        ),
        device=cfg["device"],
        seconds=curve[-1]["elapsed_seconds"],
        peak_bytes=max(r["peak_bytes"] for r in curve[1:]),
        updates=curve[-1]["step"],
        windows_per_s=sum(r["examples"] for r in curve[1:])
        / sum(r["seconds"] for r in curve[1:]),
    )


def sanity(cfg, folder, data, train, mu, sd):
    torch.manual_seed(cfg["seed"])
    net = network(cfg["kind"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0)
    x, y = batch(data, train[::200], 30, 50)
    ids = (y - x[:, -1:]).square().mean((1, 2)).topk(2).indices
    x, y = x[ids], y[ids]
    check(torch.equal(net(x), persistence(x, 50)), "initial prediction")
    diagnostic(folder, net, x, y, opt, cfg, mu, sd, max_steps=4000)
    (folder / "check.pt").unlink()


class LocalNet(torch.nn.Module):
    """Run the network on Apple Silicon while keeping the FP64 scorer on CPU."""

    def __init__(self, net):
        super().__init__()
        self.model = net.to("mps")

    def forward(self, x):
        return torch.cat([self.model(chunk.to("mps")).cpu() for chunk in x.split(256)])


def fit(name):
    check(name in JOBS, "seed 42 T1 + T3 uses #4")
    trainer.deadline()
    trainer.ROOT = ROOT
    trainer.RATE = float(os.environ.get("GPU_RATE", "0"))
    _, meta, data, mu, sd, idx, val = preflight()
    cfg = settings(meta, name)
    cfg.update(
        device=torch.cuda.get_device_name() if D == "cuda" else "cpu",
        torch=str(torch.__version__),
    )
    local = os.environ.get("VIDEO_MPS") == "1"
    if local:
        check(D == "cpu" and torch.backends.mps.is_available(), "MPS unavailable")
        cfg["device"] = "Apple MPS"
    folder, path = paths(name)
    folder.mkdir(exist_ok=False, parents=True)
    write(folder / "config.json", cfg)
    sanity(cfg, folder, data, idx, mu, sd)
    if D == "cuda":
        torch.cuda.reset_peak_memory_stats()
    a = args_for("t13", seed=cfg["seed"], horizon=50)
    a.kind, a.name = cfg["kind"], name
    torch.manual_seed(a.seed)
    base = network(a.kind)
    net = LocalNet(base) if local else base
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=cfg["weight_decay"])
    torch.manual_seed(a.seed)
    best, chosen, step, start = float("inf"), 0, 0, time.time()
    with (folder / "curve.jsonl").open("x") as f:
        for epoch in range(cfg["epochs"] + 1):
            trainer.deadline()
            r = (
                trainer.one_epoch(a, net, opt, data, idx, step, start)
                if epoch
                else {"step": 0}
            )
            step = r["step"]
            net.eval()
            r.update(
                epoch=epoch,
                train=evaluate(data, idx, 30, 50, net),
                val=evaluate(data, val, 30, 50, net),
            )
            if epoch and r["val"]["mse"] < best:
                best, chosen = r["val"]["mse"], epoch
                save(path, base, cfg, epoch, mu, sd)
            r.update(elapsed_seconds=time.time() - start, best_epoch=chosen)
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print(
                name,
                epoch,
                r["train"]["mse"],
                r["val"]["mse"],
                chosen,
                round(r["elapsed_seconds"], 1),
                flush=True,
            )
            if epoch - chosen >= cfg["patience"]:
                break
    verify_history(history(name), chosen, cfg)
    check(path.is_file(), "missing best model")
    print("COMPLETE", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("check", *JOBS))
    job = parser.parse_args().job
    if job == "check":
        rows, meta, data, mu, sd, train, val = preflight()
        for k in PARAMS:
            net = network(k)
            x, _ = batch(data, train[:2], 30, 50)
            check(torch.equal(net(x), persistence(x, 50)), "initial prediction")
        print(
            json.dumps(
                dict(
                    split=meta["roles_sha256"],
                    parameters=PARAMS,
                    train=len(train),
                    val=len(val),
                    tolerances=TOLERANCES,
                )
            )
        )
    else:
        fit(job)
