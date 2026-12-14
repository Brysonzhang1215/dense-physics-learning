"""Check the surface-specific partitions, export the models and summarise their scores."""

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from material import BASE, MANIFEST, EPOCHS, split
from run import write, check
from long_report import read, split_scores
from transformer_forecast import load_forecaster


def export(h, rows, held, raw):
    folder = BASE / f"h{h}"
    ck = torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
    cfg = read(folder / "config.json")
    # JSON arrays in the recorded configuration correspond to tuples in the saved state.
    check(json.loads(json.dumps(ck["config"])) == cfg, "configuration mismatch")
    roles = [(r["id"], r["split"]) for r in rows]
    digest = hashlib.sha256(json.dumps(roles).encode()).hexdigest()
    check(
        cfg["source_manifest"] == MANIFEST
        and cfg["roles_sha256"] == digest
        and cfg["held_xy"] == [list(x) for x in held]
        and cfg["h"] == h
        and ck["epoch"] == EPOCHS,
        "wrong split or checkpoint",
    )
    output = Path("models") / f"wood_30x{h}.npz"
    output.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        output,
        mean=ck["mean"].float().numpy(),
        sd=ck["sd"].float().numpy(),
        **{k: v.numpy() for k, v in ck["model"].items()},
    )
    forecast = load_forecaster(output)
    stats = {}
    for group in ["known", "wood", "paper", "tape_familiar", "tape_new", "metal"]:
        result = read(folder / (group + ".json"))
        roles = {"wood", "paper"} if group == "known" else {group}
        expected = [r for r in rows if r["split"] in roles]
        ids = {r["id"] for r in expected}
        check(
            set(result["trained"]["trial_errors"])
            == ids
            == set(result["persistence"]["trial_errors"]),
            "trial mismatch",
        )
        check(
            result["windows"] == sum(r["n"] - 29 - h for r in expected), "window count"
        )
        scores = split_scores(result, h)
        with np.load(folder / (group + ".npz")) as sample:
            x = raw[sample["start"][:, None] - np.arange(30, 0, -1)]
            y = forecast(x)
            np.testing.assert_allclose(y, sample["trained"], rtol=0, atol=0.1)
            print(
                h,
                group,
                "replayed",
                len(x),
                "windows, max raw difference",
                np.max(abs(y - sample["trained"])),
            )
        stats[group] = scores
    write(folder / "summary.json", stats)


if __name__ == "__main__":
    torch.set_num_threads(4)
    manifest = Path("results/manifest.json")
    check(
        hashlib.sha256(manifest.read_bytes()).hexdigest() == MANIFEST, "wrong manifest"
    )
    data = np.load("data/raw.npy", mmap_mode="r")
    records, positions = split(read(manifest))
    for horizon in (30, 50):
        export(horizon, records, positions, data)
