"""One fixed full-development refit per native forecast task. Never choose on outer tests."""

import argparse
import json
import time

import torch
from run import CONFIG, check, write, load, starts, scale, save, resume, persistence
from debug_train import MANIFEST, ROOT, one_epoch, setup, deadline
from evaluate import report, threshold


def refit(key):
    raw, rows, sha = load()
    check(sha == MANIFEST, "frozen manifest")
    folder = ROOT / ("shared_" + key)
    selection = json.loads((folder / "config.json").read_text())
    curve = [json.loads(x) for x in (folder / "curve.jsonl").read_text().splitlines()]
    i, h = CONFIG[key]
    epoch = min(curve, key=lambda x: x["val"]["mse"])["epoch"]
    check(
        (
            selection["i"],
            selection["h"],
            selection["seed"],
            selection["width"],
            selection["kind"],
            epoch,
        )
        == (i, h, 42, 64, "shared", 19),
        "selection changed",
    )
    refit_selected(folder, selection, epoch, raw, rows, sha)


def refit_selected(folder, selection, epoch, raw, rows, sha):
    """Refit an already locked configuration on the original development split."""
    check(
        selection["source_manifest"] == sha and not selection["alt"], "split mismatch"
    )
    check(0 < epoch <= selection["epochs"], "no trained checkpoint selected")
    i, h = selection["i"], selection["h"]
    out = folder / "refit"
    out.mkdir(exist_ok=False)
    args = argparse.Namespace(**selection)
    args.trace = False
    args.name = out.relative_to(ROOT).as_posix()
    development = ["train", "val"]
    data, mu, sd = scale(raw, rows, development)
    idx = starts(rows, development, i, h)
    check(len(idx) == args.train + args.val, "refit window count")
    m, opt = setup(args)
    torch.manual_seed(args.seed)
    meta = dict(
        name=args.name,
        context=i,
        horizon=h,
        kind=args.kind,
        width=args.width,
        seed=args.seed,
        epochs=epoch,
        manifest=sha,
        split=development,
        windows=len(idx),
        rate=args.lr,
    )
    write(out / "config.json", meta)
    start = time.time()
    step = 0
    with (out / "fit.jsonl").open("x") as f:
        for ep in range(1, epoch + 1):
            deadline()
            r = one_epoch(args, m, opt, data, idx, step, start)
            step = r["step"]
            r.update(epoch=ep)
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print(
                folder.name, ep, round(r["seconds"], 3), r["online"]["mse"], flush=True
            )
            save(out / "final.pt", m, opt, ep, step, meta, mu, sd)
    check(
        resume(out / "final.pt", m, opt, meta, mu, sd) == (epoch, step), "refit state"
    )
    m.eval()
    with torch.no_grad():
        cut = threshold(data, idx, i, h)
        common = threshold(data, starts(rows, development, 50, 25) + 50 - i, i, 10)
        models = {"persistence": lambda x: persistence(x, h), "trained": m}
        for split in ["A", "B"]:
            report(
                out,
                split,
                rows,
                data,
                starts(rows, [split], i, h),
                i,
                h,
                sd,
                mu,
                models,
                cut,
            )
            report(
                out,
                split + "_common",
                rows,
                data,
                starts(rows, [split], 50, 25) + 50 - i,
                i,
                10,
                sd,
                mu,
                {k: lambda x, fn=fn: fn(x)[:, :10] for k, fn in models.items()},
                common,
            )


if __name__ == "__main__":
    for key in "AB":
        refit(key)
