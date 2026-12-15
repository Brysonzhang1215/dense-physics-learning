"""Full-data debugging on inner splits only. All reported losses use absolute targets."""

import argparse
import json
import os
from pathlib import Path
import time
import hashlib
from collections import defaultdict

import numpy as np
import torch

from debug_models import build
from run import (
    check,
    write,
    load,
    batch,
    scale,
    starts,
    sync,
    save,
    resume,
    metrics,
    summary,
    diagnostic,
    evaluate,
    persistence,
    D,
    RATE,
)
from evaluate import report, threshold

ROOT = Path("debug_results")
MANIFEST = "6b3c95924d169f41ce0767e3d0dbc848c744e88f0c6a321ab5374617d6789dac"


def positions(rows):
    # Independently withhold a second set from original training. Original
    # validation and both outer sets are entirely unused in this stress test.
    groups = defaultdict(list)
    for r in rows:
        obj = "wood" if r["object"].startswith("woodBar") else r["object"]
        groups[obj, r["x"], r["y"]].append(r)
    selected = set()
    rng = np.random.default_rng(2026)
    for obj in sorted(set(k[0] for k in groups)):
        valid = [k for k in groups if k[0] == obj and groups[k][0]["split"] == "val"]
        for v in valid:
            pool = sorted(
                k
                for k in groups
                if k[0] == obj
                and k not in selected
                and groups[k][0]["split"] == "train"
                and len(groups[k]) == len(groups[v])
                and groups[k][0]["angle"] == groups[v][0]["angle"]
            )
            selected.add(pool[rng.integers(len(pool))])
    new = []
    for k, g in groups.items():
        if g[0]["split"] == "train":
            new.extend(dict(r, split="val" if k in selected else "train") for r in g)
    new.sort(key=lambda r: r["start"])
    check(sum(r["split"] == "val" for r in new) == 130, "alternate validation size")
    return new


def deadline():
    if time.time() >= float(os.environ["STOP_AT"]):
        raise TimeoutError("training cutoff")


def context(args):
    i, h = args.i, args.h
    raw, rows, sha = load()
    check(sha == MANIFEST, "split mismatch")
    if args.alt:
        rows = positions(rows)
    else:
        rows = [r for r in rows if r["split"] in {"train", "val"}]
    # Holdouts absent from all fitting and scoring indices. Absolute offsets retained.
    data, mu, sd = scale(raw, rows, ["train"])
    idx = starts(rows, ["train"], i, h)
    val = starts(rows, ["val"], i, h)
    check(
        len(idx)
        == sum(max(0, r["n"] - i - h + 1) for r in rows if r["split"] == "train"),
        "windows",
    )
    check(torch.isfinite(data).all(), "non-finite input")
    ids = {s: [r["id"] for r in rows if r["split"] == s] for s in ["train", "val"]}
    subsha = hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()
    out = ROOT / args.name
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        vars(args),
        source_manifest=sha,
        split_sha=subsha,
        train=len(idx),
        val=len(val),
        batch=256,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name() if D == "cuda" else "cpu",
    )
    return rows, data, mu, sd, idx, val, out, meta


def setup(a, decay=1e-4):
    torch.manual_seed(a.seed)
    m = build(a.kind, a.i, a.h, a.width).to(D)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=decay)
    return m, opt


def sanity(a, data, idx, out, meta, mu, sd):
    model, opt = setup(a, 0)
    # Two short motion examples from non-overlapping training grasps.
    x, y = batch(data, idx[::200], a.i, a.h)
    ids = (y - x[:, -1:]).square().mean((1, 2)).topk(2).indices
    x, y = x[ids], y[ids]
    check(torch.equal(model(x), persistence(x, a.h)), "zero step")
    # The bounded recurrent head starts at zero. Give the tiny check more
    # steps for T5 only. Discard its weights before the actual fit.
    limit = 4000 if a.kind == "t5" else 400
    try:
        diagnostic(out, model, x, y, opt, meta, mu, sd, max_steps=limit)
    except ValueError as err:
        if str(err) != "overfit":
            raise
        # A shared filter must fit the same temporal rule across all channels.
        # A sudden motion can be unpredictable from a flat past.
        write(
            out / "tiny_failure.json",
            dict(reason=str(err), train_starts=idx[::200][ids].tolist()),
        )
        model, opt = setup(a, 0)
        s = torch.linspace(-1, 1, 72, device=D)[None, None, :]
        ts = torch.arange(a.i + a.h, device=D)[None, :, None] / a.i
        z = ts * s
        # In 50-frame diagnostics a ramp can reach 50 times the observed
        # step size. Keep the same 90% criterion and allow extra updates.
        diagnostic(
            out,
            model,
            z[:, : a.i],
            z[:, a.i :],
            opt,
            meta,
            mu,
            sd,
            max_steps=4000 if a.h == 50 else limit,
        )
    (out / "check.pt").unlink()


def one_epoch(a, m, opt, data, indices, step, start, bench=False, val=None):
    m.train()
    sync()
    stamp = time.time()
    indices = indices[torch.randperm(len(indices), device=D)]
    if bench:
        indices = indices[: 512 * 256]
    sums = torch.zeros(2, a.h, device=D, dtype=torch.float64)
    norms = []
    fetch = 0.0
    count = 0
    for b in indices.split(256):
        try:
            tick = time.perf_counter()
            x, y = batch(data, b, a.i, a.h)
            fetch += time.perf_counter() - tick
            opt.zero_grad(set_to_none=True)
            p = m(x)
            check(p.shape == y.shape, "shape")
            e = p - y
            loss = e.square().mean()
            # Any non-finite loss, prediction or gradient aborts this batch.
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                m.parameters(), 1.0, error_if_nonfinite=True
            )
            check(torch.isfinite(loss.detach()), "invalid loss")
            opt.step()
            norms.append(norm)
            sums += metrics(e.detach())
            count += len(b)
            step += 1
            if (
                not bench
                and a.trace
                and step in (1, 4, 16, 32, 64, 128, 256, 512, 1024)
            ):
                # These extra full-split evaluations are diagnostic only.
                m.eval()
                snapshot = dict(step=step)
                for name, split in [("train", indices), ("val", val)]:
                    snapshot[name] = evaluate(data, split, a.i, a.h, m)["mse"]
                with (ROOT / a.name / "early.jsonl").open("a") as fp:
                    print(json.dumps(snapshot, allow_nan=False), file=fp)
                m.train()
            if step % 100 == 0:
                deadline()
                check(
                    all(torch.isfinite(p).all() for p in m.parameters()),
                    "invalid weights",
                )
        except Exception as exc:
            write(
                ROOT / a.name / "failure.json",
                dict(error=str(exc), starts=b.tolist(), step=step),
            )
            raise
    check(count == len(indices), "coverage")
    check(all(torch.isfinite(p).all() for p in m.parameters()), "invalid weights")
    sync()
    elapsed = time.time() - stamp
    norms = torch.stack(norms)
    return dict(
        step=step,
        examples=count,
        updates=len(norms),
        seconds=elapsed,
        windows_s=count / elapsed,
        started=stamp,
        finished=time.time(),
        peak_bytes=torch.cuda.max_memory_allocated() if D == "cuda" else 0,
        online=summary(sums, count),
        lr=opt.param_groups[0]["lr"],
        grad_norm=norms.mean().item(),
        clip_fraction=(norms > 1.0).float().mean().item(),
        fetch_host_fraction=fetch / elapsed,
        elapsed_usd=RATE * (time.time() - start) / 3600,
    )


def benchmark(a, data, idx, out):
    m, opt = setup(a)
    if D == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(15):
        x, y = batch(data, idx[:256], a.i, a.h)
        opt.zero_grad(set_to_none=True)
        (m(x) - y).square().mean().backward()
        opt.step()
    sync()
    if a.mode == "pair":
        (out / "ready").touch()
        bound = time.time() + 90
        while not (ROOT / a.partner / "ready").exists():
            check(time.time() < bound, "pair timeout")
            time.sleep(0.05)
    stats = one_epoch(a, m, opt, data, idx, 0, time.time(), True)
    stats["epoch_usd"] = len(idx) / stats["windows_s"] * RATE / 3600
    write(out / (a.mode + ".json"), stats)
    print(a.name, a.mode, stats["windows_s"], stats["peak_bytes"], flush=True)


def flags(history, r):
    issues = []
    if r["clip_fraction"] > 0.1:
        issues.append("frequent clipping")
    if r["val_skill"] < 0:
        issues.append("validation below persistence")
    if len(history) >= 3:
        if all(e["val"]["mse"] > history[-3]["val"]["mse"] for e in [*history[-2:], r]):
            issues.append("validation deterioration")
        if all(
            e["train"]["mse"] > history[-3]["train"]["mse"] * 2
            for e in [*history[-2:], r]
        ):
            issues.append("training loss explosion")
        if (
            min(e["train"]["mse"] for e in [*history[-2:], r])
            > 0.999 * history[-3]["train"]["mse"]
        ):
            issues.append("training plateau")
    return issues


def train(a, *, epoch_hook=None):
    deadline()
    rows, data, mu, sd, idx, val, out, meta = context(a)
    if a.mode in ("solo", "pair"):
        if a.mode == "solo":
            sanity(a, data, idx, out, meta, mu, sd)
        return benchmark(a, data, idx, out)
    check(not (out / "curve.jsonl").exists(), "Use a new run ID")
    if not (out / "solo.json").exists():
        sanity(a, data, idx, out, meta, mu, sd)
    check((out / "sanity.json").exists(), "sanity missing")
    if D == "cuda":
        torch.cuda.reset_peak_memory_stats()
    m, opt = setup(a)
    meta["params"] = sum(p.numel() for p in m.parameters())
    write(out / "config.json", meta)
    torch.manual_seed(a.seed)
    step = 0
    history = []
    best = 0
    start = time.time()
    with (out / "curve.jsonl").open("x") as f:
        for epoch in range(a.epochs + 1):
            deadline()
            r = (
                one_epoch(a, m, opt, data, idx, step, start, val=val)
                if epoch
                else dict(step=0, examples=0, updates=0, clip_fraction=0.0)
            )
            step = r["step"]
            m.eval()
            r["epoch"] = epoch
            # Re-evaluate all training windows at the same weights as validation.
            for name, v in [("train", idx), ("val", val)]:
                r[name] = evaluate(data, v, a.i, a.h, m)
                if not epoch:
                    baseline = evaluate(
                        data, v, a.i, a.h, lambda x: persistence(x, a.h)
                    )
                    check(
                        np.isclose(r[name]["mse"], baseline["mse"], rtol=1e-6),
                        "init must equal persistence",
                    )
                r[name + "_skill"] = (
                    1 - r[name]["mse"] / (history[0] if epoch else r)[name]["mse"]
                )
            if epoch_hook is not None:
                epoch_hook(r, m, data, idx, val)
            if epoch == 0 or r["val"]["mse"] < history[best]["val"]["mse"]:
                best = epoch
                save(out / "best.pt", m, opt, epoch, step, meta, mu, sd)
            r["best_epoch"] = best
            r["flags"] = flags(history, r)
            r["elapsed_seconds"] = time.time() - start
            r["elapsed_usd"] = r["elapsed_seconds"] * RATE / 3600
            history.append(r)
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print(
                a.name,
                epoch,
                r["train"]["mse"],
                r["val"]["mse"],
                round(r["val_skill"], 4),
                best,
                flush=True,
            )
            if epoch - best >= 10:
                break
    # Reload best snapshot and check against validation before control tests.
    ep, step = resume(out / "best.pt", m, opt, meta, mu, sd)
    check(ep == best and step == history[best]["step"], "reload")
    m.eval()
    with torch.no_grad():
        check(
            np.isclose(
                evaluate(data, val, a.i, a.h, m)["mse"],
                history[best]["val"]["mse"],
                rtol=1e-5,
            ),
            "validation replay",
        )
        probes(a, m, rows, data, idx, val, out, sd, mu)


def probes(a, m, rows, data, idx, val, out, sd, mu):
    # A cyclic shift pairs predictions with different grasps. Keep each original
    # last observation fixed, swapping only the model's learned change.
    shifted = val.roll(len(val) // 2)
    ends = torch.tensor([r["start"] + r["n"] for r in rows], device=D)
    check(
        (
            torch.bucketize(shifted, ends, right=True)
            != torch.bucketize(val, ends, right=True)
        ).all(),
        "control not disjoint",
    )
    other = []
    for ids in shifted.split(1024):
        inputs, _ = batch(data, ids, a.i, a.h)
        other.append(m(inputs) - inputs[:, -1:])
    mismatch = iter(other)
    models = {
        "persistence": lambda x: persistence(x, a.h),
        "trained": m,
        "shuffled": lambda x: x[:, -1:] + next(mismatch),
    }
    report(
        out,
        "val",
        rows,
        data,
        val,
        a.i,
        a.h,
        sd,
        mu,
        models,
        threshold(data, idx, a.i, a.h),
    )
    print("COMPLETE", a.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trace", action="store_true")
    p.add_argument("name")
    p.add_argument("kind")
    p.add_argument("i", type=int)
    p.add_argument("h", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100, choices=range(1, 101))
    p.add_argument("--alt", action="store_true")
    p.add_argument("--mode", choices=["fit", "solo", "pair"], default="fit")
    p.add_argument("--partner")
    args = p.parse_args()
    train(args)
