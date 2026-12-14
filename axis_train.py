"""Issue 3. Use the original full-window trainer with new validation diagnostics."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import debug_train as trainer
from run import check, load, starts, scale, write, batch, D
from debug_models import build

ROOT = Path("axis_results")
SPLIT = "066e4afdb2fa3ae17ba2119f2f7177d3031c97c0f93c81965e3021255cffec6b"
WIDTH = dict(transformer=24, t1=24, t3=24, t13=24, shared=64, t2=24, t4=24, t5=24)
COUNTS = dict(
    transformer=10380,
    t1=12828,
    t3=10428,
    t13=12876,
    shared=8900,
    t2=12828,
    t4=15252,
    t5=9183,
)


def args_for(kind, seed=42, mode="fit", partner=None):
    return argparse.Namespace(
        name=f"{kind}_{seed}",
        kind=kind,
        seed=seed,
        i=30,
        h=30,
        width=WIDTH[kind],
        lr=0.001,
        epochs=30,
        trace=False,
        alt=False,
        partner=partner,
        mode=mode,
    )


def verified_data():
    raw, rows, sha = load()
    check(sha == trainer.MANIFEST, "manifest changed")
    rows = [r for r in rows if r["split"] in ("train", "val")]
    data, mu, sd = scale(raw, rows, ["train"])
    train, val = [starts(rows, [k], 30, 30) for k in ("train", "val")]
    check((len(train), len(val)) == (483455, 19633), "window count")
    from axis_metrics import _validate_indices

    _validate_indices(rows, train, val, len(data))
    for ids in (train, val):
        x, y = batch(data, ids[::1000], 30, 30)
        check(
            torch.equal(x[:, -1], data[ids[::1000] + 29])
            and torch.equal(y[:, 0], data[ids[::1000] + 30])
            and torch.equal(y[:, -1], data[ids[::1000] + 59]),
            "misalignment",
        )
    return rows, data, mu, sd, train, val


def preflight():
    rows, data, mu, sd, train, val = verified_data()
    check(torch.isfinite(mu).all() and (sd > 0).all(), "invalid scaler")
    sizes = {
        k: sum(p.numel() for p in build(k, 30, 30, v).parameters())
        for k, v in WIDTH.items()
    }
    check(sizes == COUNTS, "model size changed")
    # Independently compare the scaler to a direct pass over training frames.
    arr, _, _ = load()
    ids = starts(rows, ["train"], 1, 0)
    frames = arr[ids].double()
    torch.testing.assert_close(frames.mean(0), mu)
    torch.testing.assert_close(frames.std(0, unbiased=False), sd)
    torch.testing.assert_close(data[ids] * sd.float() + mu.float(), arr[ids])
    record = dict(
        device=torch.cuda.get_device_name() if D == "cuda" else "cpu",
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        train=len(train),
        validation=len(val),
        train_trials=sum(r["split"] == "train" for r in rows),
        validation_trials=sum(r["split"] == "val" for r in rows),
        manifest=trainer.MANIFEST,
        training_frames=len(ids),
        params=sizes,
        usd_per_hour=trainer.RATE if D == "cuda" else 0.0,
        batch=256,
        updates_per_epoch=(len(train) + 255) // 256,
        max_epochs=30,
        patience=10,
        weight_decay=0.0001,
        clip_norm=1.0,
        optimizer="AdamW",
        lr=0.001,
        precision="float32",
    )
    print(json.dumps(record))
    ROOT.mkdir(exist_ok=True)
    write(ROOT / ("preflight_" + D + ".json"), record)


class LogEpoch:
    cuts = None

    @torch.inference_mode()
    def __call__(self, r, model, data, train, val):
        from axis_metrics import score_epoch, train_thresholds

        if self.cuts is None:
            self.cuts = train_thresholds(data, train)
        r["validation_details"] = score_epoch(
            model, data, train, val, thresholds=self.cuts
        )
        np.testing.assert_allclose(
            r["validation_details"]["lead_mse"], r["val"]["lead_mse"], rtol=2e-4
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=[*WIDTH, "preflight"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["fit", "solo", "pair"], default="fit")
    parser.add_argument("--partner")
    p = parser.parse_args()
    if D == "cuda":
        trainer.RATE = float(os.environ["GPU_RATE"])
        check(0 < trainer.RATE <= 2.0, "hourly rate outside approved range")
    if p.kind == "preflight":
        return preflight()
    trainer.ROOT = ROOT
    a = args_for(p.kind, p.seed, p.mode, p.partner)
    check(
        (ROOT / "preflight_cuda.json").is_file() and D == "cuda",
        "run CUDA preflight first",
    )
    if p.mode == "fit":
        cost = json.loads((ROOT / a.name / "solo.json").read_text())
        check(
            cost["updates"] == 512
            and cost["windows_s"] > 0
            and cost["peak_bytes"]
            < torch.cuda.get_device_properties(0).total_memory * 0.88,
            "benchmark gate",
        )
    trainer.train(a, epoch_hook=LogEpoch())


if __name__ == "__main__":
    main()
