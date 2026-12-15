"""Train the regularized #5 joint model using training and validation grasps only."""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch import nn

from run import batch, check, persistence, write
from video_model import VideoTransformer
from video_train import PARAMS, SEEDS, preflight, save

ROOT = Path("regularized_results")
BATCH = 256
EVERY = 128
PATIENCE = 5
MAX_PASSES = 3
TRAIN_PROBE = 8192
DROP = 0.15
LR = 0.0008
DECAY = 0.05


def model():
    """Keep the full 144-token attention and original 129,344 trainable parameters."""
    net = VideoTransformer()
    for block in net.blocks:
        block.project = nn.Sequential(block.project, nn.Dropout(DROP))
        block.ff.append(nn.Dropout(DROP))
    # Prevent the residual stream's magnitude growing unchecked before readout.
    net.blocks.append(nn.LayerNorm(64, elementwise_affine=False))
    net.readout = nn.Sequential(nn.Dropout(DROP), net.readout)
    check(sum(p.numel() for p in net.parameters()) == PARAMS["video"], "size")
    return net


def augment(x, y, rng):
    """Keep each taxel's XYZ triplet and use the same map on all 80 frames."""
    b = len(x)
    # Axis polarity is global within a window. Taxel labels are shuffled
    # independently per example to discourage location-specific shortcuts.
    order = torch.rand((b, 24), generator=rng).argsort(1)
    sign = 2 * torch.randint(2, (b, 1, 1, 3), generator=rng) - 1
    order, sign = order.to(x.device), sign.to(x.device, x.dtype)

    def transform(z):
        v = z.reshape(b, -1, 24, 3)
        idx = order[:, None, :, None].expand_as(v)
        return (torch.gather(v, 2, idx) * sign).flatten(2)

    return transform(x), transform(y)


def probe(train):
    """A single fixed training subset, independent of the training permutations."""
    gen = torch.Generator().manual_seed(20261215)
    idx = torch.randperm(len(train), generator=gen)[:TRAIN_PROBE]
    return train[idx.to(train.device)]


def schedule(step, total):
    # Short warmup, then a smooth decay to 10% of the initial rate.
    if step <= 64:
        return LR * step / 64
    return LR * (0.55 + 0.45 * math.cos(math.pi * (step - 64) / (total - 64)))


@torch.inference_mode()
def evaluate(net, data, ids, device):
    net.eval()
    errors = []
    for ii in ids.split(BATCH):
        x, y = batch(data, ii, 30, 50)
        pred = net(x.to(device)).to(y.device)
        errors.append((pred - y).square().sum((0, 2)).cpu().double())
    lead = torch.stack(errors).sum(0) / (len(ids) * 72)
    check(torch.isfinite(lead).all(), "invalid validation loss")
    return lead


def choose(trace):
    """Persistence at step zero remains eligible if no trained checkpoint wins."""
    check(trace and all(math.isfinite(x["val_mse"]) for x in trace), "invalid curve")
    return min(trace, key=lambda x: (x["val_mse"], x["step"]))


def fit(seed, device, prepared):
    _, meta, data, mu, sd, train, val = prepared
    steps_per_pass = math.ceil(len(train) / BATCH)
    total = MAX_PASSES * steps_per_pass
    folder = ROOT / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    net = model().to(device)
    order = torch.Generator().manual_seed(seed)
    augmentation = torch.Generator().manual_seed(1000 + seed)
    cfg = dict(
        meta,
        seed=seed,
        kind="regularized",
        width=64,
        params=PARAMS["video"],
        device=str(device),
        torch=str(torch.__version__),
        lr=LR,
        weight_decay=DECAY,
        tolerance_sd=0.05,
        reference_tolerance_sd=0.10,
        dropout=DROP,
        epochs=MAX_PASSES,
        patience=PATIENCE,
        patience_unit="validation checks",
        validation_every=EVERY,
        training_probe=TRAIN_PROBE,
        probe_seed=20261215,
        warmup=64,
        schedule="cosine to 0.1x",
        max_updates=total,
        augmentation="taxel permutation and XYZ sign per window",
        final_layer_norm=True,
        checkpoint_epoch_unit="optimizer step",
    )
    write(folder / "config.json", cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=DECAY)
    fixed = probe(train)
    trace = []
    seen = step = stale = 0
    t0 = time.monotonic()
    x, _ = batch(data, train[:3], 30, 50)
    with torch.no_grad():
        check(
            torch.equal(net.eval()(x.to(device)).cpu(), persistence(x, 50).cpu()),
            "initialization",
        )

    def measure():
        v = evaluate(net, data, val, device)
        t = evaluate(net, data, fixed, device)
        rec = dict(
            step=step,
            windows=seen,
            epoch=seen / len(train),
            train_mse=t.mean().item(),
            val_mse=v.mean().item(),
            val_by_lead=v.tolist(),
            lr=opt.param_groups[0]["lr"] if step else 0,
            seconds=time.monotonic() - t0,
        )
        trace.append(rec)
        improved = choose(trace)["step"] == step
        if improved:
            save(folder / "selected.npz", net, cfg, step, mu, sd)
        with (folder / "curve.jsonl").open("a") as f:
            print(json.dumps(rec, allow_nan=False), file=f)
        print(
            seed,
            step,
            f"train {rec['train_mse']:.6f} val {rec['val_mse']:.6f}",
            f"best {choose(trace)['step']} time {rec['seconds']:.1f}",
            flush=True,
        )
        net.train()
        return improved

    measure()
    for _ in range(MAX_PASSES):
        idx = train[torch.randperm(len(train), generator=order).to(train.device)]
        for ids in idx.split(BATCH):
            step += 1
            x, y = augment(*batch(data, ids, 30, 50), augmentation)
            opt.param_groups[0]["lr"] = schedule(step, total)
            opt.zero_grad(set_to_none=True)
            loss = (net(x.to(device)) - y.to(device)).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            seen += len(ids)
            if step % EVERY == 0 or step == total:
                stale = 0 if measure() else stale + 1
                if stale == PATIENCE:
                    break
        if stale == PATIENCE:
            break
    winner = choose(trace)
    write(
        folder / "selection.json",
        dict(
            step=winner["step"],
            val_mse=winner["val_mse"],
            stopped=step,
            reason="patience" if stale == PATIENCE else "budget",
            seconds=time.monotonic() - t0,
        ),
    )
    print("COMPLETE", seed, winner["step"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", type=int, nargs="+", choices=SEEDS)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cuda")
    args = parser.parse_args()
    prepared = preflight()
    for seed in args.seeds:
        fit(seed, args.device, prepared)
