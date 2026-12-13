"""Replay checkpoints on CPU, use identical forecast origins and paired grasp summaries."""

import json
import numpy as np
import torch

import run
from debug_models import build
from debug_train import MANIFEST, ROOT, positions


def load_model(folder):
    ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    cfg = ck["config"]
    assert cfg["source_manifest"] == MANIFEST
    net = build(cfg["kind"], cfg["i"], cfg["h"], cfg["width"])
    net.load_state_dict(ck["model"])
    return net.eval(), ck


def summary(d):
    # Preserve all repetitions of each unique position together for resampling.
    def groups(m):
        return np.array([d[m]["trial_errors"][key] for key in keys])

    keys = sorted(d["trained"]["trial_errors"])
    p, t = groups("persistence"), groups("trained")
    group_keys = [(k.split("/")[1], k.split("/")[2]) for k in keys]
    group_keys = [
        ("wood" if k.startswith("woodBar") else k, "_".join(g.split("_")[:3]))
        for k, g in group_keys
    ]
    _, codes = np.unique(group_keys, axis=0, return_inverse=True)
    codes = codes.ravel()
    wins = np.bincount(codes, weights=p - t) > 0
    draw = np.random.default_rng(42).integers(0, len(wins), (2000, len(wins)))
    ratios = 1 - np.bincount(codes, weights=t)[draw].sum(1) / np.bincount(
        codes, weights=p
    )[draw].sum(1)
    return dict(
        grasp_wins=int((p > t).sum()),
        grasps=len(t),
        position_groups=len(wins),
        groups_better=int(wins.sum()),
        grasp_skill=1 - t.sum() / p.sum(),
        bootstrap_position_95=np.percentile(ratios, [2.5, 97.5]).tolist(),
    )


@torch.inference_mode()
def replay():
    torch.set_num_threads(3)
    run.D = "cpu"
    raw, rows, sha = run.load()
    assert sha == MANIFEST
    table = {}
    for p in sorted(ROOT.glob("*/best.pt")):
        folder = p.parent
        net, ck = load_model(folder)
        c = ck["config"]
        v = json.loads((folder / "val.json").read_text())
        log = [
            json.loads(line)
            for line in (folder / "curve.jsonl").read_text().splitlines()
        ]
        assert ck["epoch"] == log[-1]["best_epoch"]
        assert all(
            line["examples"] == c["train"]
            and line["updates"] == (c["train"] + 255) // 256
            for line in log[1:]
        )
        i, h = c["i"], c["h"]
        use = positions(rows) if c["alt"] else rows
        data = (raw - ck["mean"].float()) / ck["sd"].float()
        idx = run.starts(use, ["val"], i, h)
        fresh = run.evaluate(data, idx, i, h, net)["mse"]
        np.testing.assert_allclose(fresh, v["trained"]["mse"], rtol=0.002)
        record = dict(
            i=i,
            h=h,
            params=c["params"],
            seed=c["seed"],
            epochs=len(log) - 1,
            best=ck["epoch"],
            initial=log[0]["val"]["mse"],
            train=log[ck["epoch"]]["train"]["mse"],
            val=v["trained"]["mse"],
            skill=v["trained"]["skill"],
            shuffled=v["shuffled"]["mse"],
            cpu_replay=fresh,
            **summary(v)
        )
        if not c["alt"]:
            # Starting frame 50 through N-25 inclusive, target leads 1..5 or 1..10.
            common = run.starts(use, ["val"], 50, 25) + 50 - i
            for length in (5, 10):
                if h < length:
                    continue
                record["common" + str(length)] = run.evaluate(
                    data, common, i, length, lambda x: net(x)[:, :length]
                )["mse"]
                record["base" + str(length)] = run.evaluate(
                    data, common, i, length, lambda x: run.persistence(x, length)
                )["mse"]
        if (folder / "refit").exists():
            for s in ["A", "B", "A_common", "B_common"]:
                d = json.loads((folder / "refit" / (s + ".json")).read_text())
                record["test_" + s] = dict(
                    mse=d["trained"]["mse"],
                    base=d["persistence"]["mse"],
                    skill=d["trained"]["skill"],
                    **summary(d)
                )
        table[folder.name] = record
        print(
            folder.name,
            record["best"],
            record["val"],
            record["grasp_wins"],
            record.get("common10"),
            flush=True,
        )
    run.write(ROOT / "comparison.json", table)


if __name__ == "__main__":
    replay()
