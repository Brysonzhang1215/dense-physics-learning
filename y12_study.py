"""Matched 20M retraining and paired scoring without the Y channel of sensor 12."""

from pathlib import Path

import numpy as np
import torch

from axis_weights import load_selection
from capacity_study import CapacityStudy
from grasp_context import context_table
from grasp_study import evaluate
from run import check, starts, write
from transfer_channel import Y12, without_y12
from transfer_train import metrics, validation_masks
from twenty_study import PARAMS, RECIPES as PRIOR, ROOT as ORIGINAL, WIDTH
from video_train import SEEDS, preflight, sha
from width_study import model

ROOT = Path("y12_results")
RECIPES = {
    "scale": dict(PRIOR["scale"], model=dict(PRIOR["scale"]["model"], remove_y12=True))
}
# Published 20M checkpoints at 3df9894. Pin the original selections before training.
CONTROLS = {
    42: (3840, "1616570b80d2baa7abfa4257449182b587b1e72579c381cdbccd20bc6ce8a323"),
    43: (4864, "d1f33a9e1c1c2394678c580b07bfaa8be3a0cc51d6d7ba1cc4467a1318716ecc"),
    44: (6656, "d039ed47ab6a4bf08c0be3a40f6c0dc3ed4d838be7eb3aa1c1d838f2b1660d49"),
}


def retained(prepared):
    # The source scaler works independently on each channel using training frames.
    rows, meta, data, mu, sd, train, val = prepared
    meta = dict(meta, channels=71, removed_channel=dict(taxel=12, axis="Y", index=Y12))
    return rows, meta, without_y12(data), without_y12(mu), without_y12(sd), train, val


def original(seed, meta, mu, sd):
    path = ORIGINAL / f"scale_{seed}" / "selected.npz"
    step, digest = CONTROLS[seed]
    check(sha(path) == digest, "original checkpoint changed")
    ck = load_selection(path)
    cfg = ck["config"]
    check(
        ck["epoch"] == step
        and cfg["seed"] == seed
        and cfg["recipe"] == PRIOR["scale"]
        and cfg["roles_sha256"] == meta["roles_sha256"]
        and cfg["params"] == PARAMS
        and cfg["width"] == WIDTH,
        "wrong control checkpoint",
    )
    torch.testing.assert_close(ck["mean"], mu.cpu())
    torch.testing.assert_close(ck["sd"], sd.cpu())
    return ck


class WithoutY12(CapacityStudy):
    def prepare(self):
        return retained(preflight())

    @torch.inference_mode()
    def score(self):
        full = preflight()
        rows, meta, data, mu, sd, train, val = retained(full)
        saved, record = self.lock(meta, mu, sd, create=True)
        print("Frozen", len(saved), "new checkpoints", flush=True)
        controls = {s: original(s, meta, full[3], full[4]) for s in SEEDS}
        keep = without_y12(torch.arange(72, device=data.device))
        _, masks = validation_masks(rows, data.device)
        ctx = context_table(rows, data, {"train", "val", "positions", "tape"})
        ids = dict(
            train=train,
            positions=starts(rows, ["positions"], 30, 50),
            tape=starts(rows, ["tape"], 30, 50),
        )
        for role, indices in ids.items():
            check(len(indices) == meta["counts"][role]["windows"], "window count")
        for seed in SEEDS:
            for name, ck, source, scale, kept in (
                ("scale", saved["scale", seed], data, sd, None),
                ("original", controls[seed], full[2], full[4], keep),
            ):
                folder = self.folder(name, seed)
                folder.mkdir(exist_ok=True)
                net = model(ck, data.device)
                replay = metrics(net, source, val, scale, masks, context=ctx, keep=kept)
                check(len(replay["channels"]) == 71, "unexpected validation channels")
                if name == "scale":
                    np.testing.assert_allclose(
                        replay["mse"],
                        record["runs"][folder.name]["validation_mse"],
                        rtol=2e-4,
                    )
                write(folder / "val.json", replay)
                for role, indices in ids.items():
                    result = evaluate(net, source, indices, ctx, keep=kept)
                    write(folder / f"{role}.json", result)
                    print(
                        folder.name, role, result["windows"], result["mse"], flush=True
                    )
                del net


STUDY = WithoutY12(ROOT, WIDTH, PARAMS, RECIPES)

if __name__ == "__main__":
    STUDY.cli(__doc__)
