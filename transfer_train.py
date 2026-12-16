"""Runpod only. Train and lock all 30→50 candidates before opening the test roles."""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from material_axis import group
from run import batch, check, persistence, write
from transfer_model import build
from video_train import SEEDS, preflight, save, sha

ROOT = Path("transfer_results")
KINDS = ("patch", "channel", "depth", "robust")
BATCH = 256
EVERY = 256
PATIENCE = 6
PASSES = 6


def folder(kind, seed):
    return ROOT / f"{kind}_{seed}"


def read(path):
    return json.loads(path.read_text())


def validation_masks(rows, device):
    """Each row assigns equal total weight to one validation XY group."""
    val = [row for row in rows if row["split"] == "val"]
    keys = sorted({group(r) for r in val})
    check(len(keys) == 8, "unexpected validation groups")
    ids = np.concatenate([np.full(r["n"] - 79, keys.index(group(r))) for r in val])
    mask = np.stack([ids == i for i in range(len(keys))])
    check(
        mask.shape == (8, 14414) and (mask.sum(0) == 1).all(), "validation assignment"
    )
    return keys, torch.as_tensor(
        mask / mask.sum(1, keepdims=True), device=device, dtype=torch.float64
    )


@torch.inference_mode()
def metrics(net, data, ids, sd, masks=None, *, context=None, keep=None):
    if net is not None:
        net.eval()
    if keep is not None:
        sd = sd.index_select(0, keep)
    all_leads = []
    channels = []
    for idx in ids.split(BATCH):
        x, y = batch(data, idx, 30, 50)
        pred = persistence(x, 50) if net is None else predict(net, x, idx, context)
        err = pred - y
        if keep is not None:
            err = err.index_select(-1, keep)
        err = err.double().square()
        all_leads.append(err.sum((0, 2)))
        channels.append(err.mean(1))
    lead = torch.stack(all_leads).sum(0) / (len(ids) * len(sd))
    check(torch.isfinite(lead).all(), "nonfinite MSE")
    per = torch.cat(channels)
    result = dict(
        mse=lead.mean().item(), raw_mse=(per.mean(0) * sd.square()).mean().item()
    )
    if masks is not None:
        result.update(
            groups=(masks @ per.mean(1)).tolist(),
            leads=lead.tolist(),
            channels=per.mean(0).tolist(),
        )
    return result


def criterion(row, base):
    """Equal weight for standardized error, sensor-unit error and macro XY error."""
    ratios = np.asarray(row["groups"]) / np.asarray(base["groups"])
    score = (
        row["mse"] / base["mse"]
        + row["raw_mse"] / base["raw_mse"]
        + float(ratios.mean())
    ) / 3
    check(math.isfinite(score), "nonfinite selection criterion")
    return score


def rate(index, total):
    if index <= 96:
        return 0.001 * index / 96
    return 0.001 * (0.55 + 0.45 * math.cos(math.pi * (index - 96) / (total - 96)))


def loss_for(kind, err):
    square = err.square().mean()
    if kind in ("depth", "robust"):
        # Preserve the large-displacement objective while giving smaller
        # corrections a useful training signal.
        return square + 0.12 * F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.04)
    return square


def budget():
    if time.time() >= int(os.environ["STOP_AT"]):
        raise TimeoutError("Runpod compute cutoff")


def predict(net, x, idx, context):
    return net(x) if context is None else net(x, context[idx])


def vary_gain(x, y, sigma, generator):
    """Use a single log gain per taxel for its full XYZ history and future."""
    noise = torch.randn((len(x), 1, 24), device=x.device, generator=generator)
    gain = (sigma * noise.clamp(-2, 2)).exp().repeat_interleave(3, dim=-1)
    origin = x[:, -1:]
    return origin + gain * (x - origin), origin + gain * (y - origin)


@torch.no_grad()
def update_average(target, source, decay, step):
    # Use an arithmetic mean until the exponential average has enough samples.
    weight = max(1 / step, 1 - decay)
    torch._foreach_lerp_(list(target.parameters()), list(source.parameters()), weight)


def fit(
    kind,
    seed,
    prepared,
    baseline,
    *,
    context=None,
    scales=None,
    output=None,
    width=48,
    early_stop=True,
    recipe=None,
):
    budget()
    check(context is not None or width == 48, "width sweep requires grasp context")
    options = recipe or {}
    peak = options.get("peak_lr", 0.001)
    decay = options.get("ema_decay", 0)
    gain_sd = options.get("gain_sd", 0)
    rows, meta, data, mu, sd, train, val = prepared
    keys, masks = validation_masks(rows, data.device)
    out = folder(kind, seed) if output is None else output
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    if context is not None:
        from transfer_channel import ChannelTransformer, without_y12

        net = ChannelTransformer(
            physics=True, width=width, **options.get("model", {})
        ).to(data.device)
        check(net.channels == data.size(-1), "channel count mismatch")
    else:
        check(recipe is None, "training recipe requires grasp context")
        net = build(kind).to(data.device)
    predictor = copy.deepcopy(net).requires_grad_(False).eval() if decay else net
    gains = torch.Generator(device=data.device).manual_seed(19000 + seed)
    shuffle = torch.Generator(device=data.device).manual_seed(seed)
    jitter = torch.Generator(device=data.device).manual_seed(9000 + seed)
    probe = train[
        torch.randperm(len(train), generator=torch.Generator().manual_seed(20261215))[
            :8192
        ].to(data.device)
    ]
    updates = math.ceil(len(train) / BATCH)
    total = updates * PASSES
    cfg = dict(
        meta,
        kind=kind,
        seed=seed,
        params=sum(p.numel() for p in net.parameters()),
        width=width,
        epochs=PASSES,
        batch=BATCH,
        validation_every=EVERY,
        patience=PATIENCE if early_stop else None,
        patience_unit="validation checks",
        validation_groups=keys,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        lr=peak,
        weight_decay=0.02,
        precision="float32",
        tolerance_sd=0.05,
        reference_tolerance_sd=0.1,
        checkpoint_epoch_unit="optimizer step",
        warmup_steps=96,
        decay="cosine to 0.1x",
        level_jitter_sd=0.08 if kind in ("depth", "robust") else 0,
        loss=(
            "MSE + 0.12 * smooth L1 (beta 0.04)"
            if kind in ("depth", "robust")
            else "MSE"
        ),
        selection="mean of validation ratios to persistence for standardized MSE, raw MSE and macro XY MSE",
    )
    if output is not None:
        from grasp_context import LAGS, WEIGHTS

        cfg.update(physics=context is not None, lag_scales=scales, experiment=out.name)
        if scales is not None:
            cfg.update(lags=LAGS, lag_weights=WEIGHTS)
            cfg["loss"] += " + scaled multi-lag change MSE"
    if recipe is not None:
        cfg["recipe"] = recipe
    write(out / "config.json", cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=peak, weight_decay=0.02)
    step = seen = stale = 0
    start = time.monotonic()
    best = None
    with torch.no_grad():
        x, _ = batch(data, train[:3], 30, 50)
        check(
            torch.equal(predict(net.eval(), x, train[:3], context), persistence(x, 50)),
            "initial output",
        )

    def measure():
        nonlocal best, stale
        budget()
        v = metrics(predictor, data, val, sd, masks, context=context)
        t = metrics(predictor, data, probe, sd, context=context)
        score = criterion(v, baseline)
        record = dict(
            step=step,
            windows=seen,
            passes=seen / len(train),
            score=score,
            val=v,
            train=t,
            seconds=time.monotonic() - start,
        )
        if best is None or score < best["score"]:
            best = record
            stale = 0
            save(out / "selected.npz", predictor, cfg, step, mu, sd)
        else:
            stale += 1
        with (out / "curve.jsonl").open("a") as f:
            print(json.dumps(record, allow_nan=False), file=f)
        print(
            kind,
            seed,
            step,
            round(t["mse"], 6),
            round(v["mse"], 6),
            round(score, 5),
            best["step"],
            round(record["seconds"], 1),
            flush=True,
        )
        net.train()

    measure()
    for _ in range(PASSES):
        perm = train[torch.randperm(len(train), device=train.device, generator=shuffle)]
        for idx in perm.split(BATCH):
            if step % 100 == 0:
                budget()
            x, y = batch(data, idx, 30, 50)
            if gain_sd:
                x, y = vary_gain(x, y, gain_sd, gains)
            if cfg["level_jitter_sd"]:
                shift = cfg["level_jitter_sd"] * torch.randn(
                    (len(x), 1, 72), device=x.device, generator=jitter
                )
                if x.size(-1) == 71:
                    # Preserve the exact augmentation stream on retained axes.
                    shift = without_y12(shift)
                x, y = x + shift, y + shift
            step += 1
            seen += len(idx)
            opt.param_groups[0]["lr"] = rate(step, total) * (peak / 0.001)
            opt.zero_grad(set_to_none=True)
            err = predict(net, x, idx, context) - y
            loss = loss_for(kind, err)
            if scales is not None:
                from grasp_context import lag_loss

                loss = loss + lag_loss(err, scales)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if decay:
                update_average(predictor, net, decay, step)
            if step % EVERY == 0 or step == total:
                measure()
                if early_stop and stale == PATIENCE:
                    break
        if early_stop and stale == PATIENCE:
            break
    result = dict(
        kind=kind,
        seed=seed,
        step=best["step"],
        score=best["score"],
        validation_mse=best["val"]["mse"],
        stopped=step,
        seconds=time.monotonic() - start,
        sha256=sha(out / "selected.npz"),
    )
    write(out / "selection.json", result)
    print("COMPLETE", kind, seed, best["step"], round(best["score"], 5), flush=True)
    return predictor.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kinds", nargs="+", choices=KINDS)
    args = parser.parse_args()
    check(
        os.environ.get("RUNPOD_POD_ID") and torch.cuda.is_available(),
        "training requires a Runpod GPU",
    )
    budget()
    prepared = preflight()
    rows, _, data, _, sd, _, val = prepared
    keys, masks = validation_masks(rows, data.device)
    baseline = metrics(None, data, val, sd, masks)
    ROOT.mkdir(exist_ok=True)
    write(ROOT / "persistence_validation.json", baseline)
    for kind in args.kinds:
        for seed in SEEDS:
            out = folder(kind, seed)
            if (out / "selection.json").is_file():
                check(
                    read(out / "selection.json")["sha256"] == sha(out / "selected.npz"),
                    "changed selection",
                )
                continue
            fit(kind, seed, prepared, baseline)
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
