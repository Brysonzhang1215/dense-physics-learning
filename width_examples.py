"""Replay seed-42 checkpoints for train and validation without fitting."""

import csv

import numpy as np
import torch

from axis_weights import load_selection
from grasp_context import features
from run import batch, check, write
from video_examples import motion
from video_train import preflight
from width_study import ROOT, TOTAL, WIDTHS, folder, lock, model


def examples(rows, data, ids, role):
    """Choose windows and their most active taxel using only the 30 inputs."""
    rms, taxels = motion(data, ids.cpu().numpy())
    targets = np.percentile(rms, [5, 50, 95])
    picks = [int(np.argmin(abs(rms - t))) for t in targets]
    indices = ids[picks]
    result, contexts = [], []
    for i, (p, s, group) in enumerate(
        zip(picks, indices.tolist(), ("low", "typical", "high"), strict=True), 1
    ):
        r = next(
            row for row in rows if row["start"] <= s <= row["start"] + row["n"] - 80
        )
        check(r["split"] == role, "incorrect example split")
        contexts.append(features(r))
        result.append(
            dict(
                id=f"{role[0].upper()}{i:02d}",
                condition=role,
                group=group,
                trial=r["id"],
                start=s,
                start_in_trial=s - r["start"],
                taxel=int(taxels[p]),
                object=r["object"],
                x=r["x"],
                y=r["y"],
                angle=r["angle"],
                history_change_rms=float(rms[p]),
                history_percentile=100 * int((rms < rms[p]).sum()) / (len(rms) - 1),
            )
        )
    x, _ = batch(data, indices, 30, 50)
    ctx = torch.tensor(contexts, device=data.device, dtype=data.dtype)
    return result, x, ctx


def export(path, raw, chosen, predictions):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["id", "axis", "frame", "actual", *(f"w{w}" for w in WIDTHS), "persistence"]
        )
        for i, ex in enumerate(chosen):
            s = ex["start"]
            for j, axis in enumerate("XYZ"):
                ch = 3 * (ex["taxel"] - 1) + j
                actual = raw[s : s + 80, ch].astype(float)
                for t, y in enumerate(actual, -29):
                    values = (
                        [predictions[w][i, t - 1, ch] for w in WIDTHS] + [actual[29]]
                        if t > 0
                        else [""] * (len(WIDTHS) + 1)
                    )
                    writer.writerow([ex["id"], axis, t, y, *values])


@torch.inference_mode()
def main():
    rows, meta, data, mu, sd, train, val = preflight()
    saved, _ = lock(meta, mu, sd)
    raw = np.load("data/raw.npy", mmap_mode="r")
    nets = {}
    for w in WIDTHS:
        for seed in (42, 43, 44):
            ck = saved[w, seed]
            end = load_selection(folder(w, seed) / "final.npz")
            check(
                end["config"] == ck["config"] and end["epoch"] == TOTAL,
                "final snapshot",
            )
            torch.testing.assert_close(end["mean"], mu.cpu())
            torch.testing.assert_close(end["sd"], sd.cpu())
            for prefix, snapshot in (("", ck), ("final_", end)):
                net = model(snapshot, data.device)
                if seed == 42:
                    nets[prefix, w] = net
    for role, name, ids in (("train", "training", train), ("val", "validation", val)):
        chosen, x, ctx = examples(rows, data, ids, role)
        for i, ex in enumerate(chosen):
            s = ex["start"]
            np.testing.assert_allclose(
                (x[i].double() * sd + mu).cpu().numpy(), raw[s : s + 30], atol=0.015
            )
            print(ex["id"], ex["trial"], s, ex["taxel"])
        write(ROOT / f"{name}_examples.json", chosen)
        for prefix in ("", "final_"):
            preds = {
                w: (nets[prefix, w](x, ctx).double() * sd + mu).cpu().numpy()
                for w in WIDTHS
            }
            check(
                all(np.isfinite(y).all() for y in preds.values()), "nonfinite forecast"
            )
            export(ROOT / f"{prefix}{name}.csv", raw, chosen, preds)


if __name__ == "__main__":
    main()
