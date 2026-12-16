"""Replay all frozen PR #6 models and export the 24 paired seed-42 windows."""

import argparse
import csv

import numpy as np
import torch

from grasp_context import context_table, features
from grasp_study import ARMS, ROOT, ChannelTransformer, evaluate, freeze
from material_axis import COUNTS
from run import batch, check, starts, write
from transfer_score import history_examples
from transfer_train import read
from video_train import preflight

ROLES = ("positions", "tape")


def windows(rows):
    """Use the original trial, start and taxel. Reject any shifted or replaced case."""
    examples = history_examples()
    expected = [f"{prefix}{i:02d}" for prefix in "AB" for i in range(1, 13)]
    check([e["id"] for e in examples] == expected, "incorrect gallery order")
    by_id = {r["id"]: r for r in rows}
    for e in examples:
        row = by_id[e["trial"]]
        role = "positions" if e["id"].startswith("A") else "tape"
        check(
            row["split"] == e["condition"] == role
            and all(row[k] == e[k] for k in ("object", "x", "y", "angle"))
            and 0 <= e["start_in_trial"] <= row["n"] - 80
            and row["start"] + e["start_in_trial"] == e["start"]
            and 1 <= e["taxel"] <= 24,
            "bad trial or start for " + e["id"],
        )
    return examples


def table(name, records):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def export(examples, raw, forecast, sd):
    readings, metrics = [], []
    for e in examples:
        name, start = e["id"], e["start"]
        ch = 3 * (e["taxel"] - 1)
        actual = raw[start : start + 80, ch : ch + 3].astype(float)
        predictions = forecast[name].copy()
        check(set(predictions) == set(ARMS), "incomplete forecasts")
        predictions["persistence"] = np.repeat(actual[29:30], 50, axis=0)
        for j, axis in enumerate("XYZ"):
            for i in range(80):
                row = dict(id=name, axis=axis, frame=i - 29, actual=actual[i, j])
                for arm, values in predictions.items():
                    row[arm] = values[i - 30, j] if i >= 30 else ""
                readings.append(row)
        for arm, pred in predictions.items():
            check(pred.shape == (50, 3) and np.isfinite(pred).all(), "bad trace")
            error = pred - actual[30:]
            metrics.append(
                dict(
                    condition=e["condition"],
                    id=name,
                    seed=42,
                    trial=e["trial"],
                    start_in_trial=e["start_in_trial"],
                    taxel=e["taxel"],
                    arm=arm,
                    xyz_mse_sd=np.mean((error / sd[ch : ch + 3]) ** 2),
                    **{
                        "rmse_" + a: np.sqrt(np.mean(error[:, j] ** 2))
                        for j, a in enumerate("xyz")
                    },
                    **{"error50_" + a: error[-1, j] for j, a in enumerate("xyz")},
                )
            )
    check(len(readings) == 5760 and len(metrics) == 120, "incomplete export")
    table("trajectories.csv", readings)
    table("examples.csv", metrics)


@torch.inference_mode()
def main(replay):
    check((ROOT / "frozen.json").exists(), "run matched score before exporting")
    rows, meta, data, mu, sd, _, _ = preflight()
    saved = freeze(ARMS, meta, mu, sd)
    examples = windows(rows)
    raw = np.load("data/raw.npy", mmap_mode="r")
    by_trial = {r["id"]: r for r in rows}
    forecast = {e["id"]: {} for e in examples}
    checked = []
    for role in ROLES:
        sample = [e for e in examples if e["condition"] == role]
        ids = starts(rows, [role], 30, 50)
        check(len(ids) == COUNTS[role][2], "wrong evaluation count")
        chosen = torch.tensor([e["start"] for e in sample], device=data.device)
        ctx = context_table(rows, data, {role})
        torch.testing.assert_close(
            ctx[chosen],
            torch.tensor(
                [features(by_trial[e["trial"]]) for e in sample], device=data.device
            ),
        )
        x, _ = batch(data, chosen, 30, 50)
        for (arm, seed), ck in saved.items():
            if seed != 42 and not replay:
                continue
            use_ctx = ARMS[arm][0]
            net = ChannelTransformer(physics=use_ctx).eval().to(data.device)
            net.load_state_dict(ck["model"])
            if seed == 42:
                pred = net(x, ctx[chosen] if use_ctx else None)
                predictions = (pred.double() * sd + mu).cpu().numpy()
                for e, values in zip(sample, predictions, strict=True):
                    c = 3 * (e["taxel"] - 1)
                    forecast[e["id"]][arm] = values[:, c : c + 3]
            if replay:
                actual = evaluate(net, data, ids, ctx if use_ctx else None)
                expected = read(ROOT / f"{arm}_{seed}" / f"{role}.json")
                check(actual.keys() == expected.keys(), "missing score")
                for k, v in actual.items():
                    if v is None or expected[k] is None:
                        check(v == expected[k], "undefined " + k)
                    else:
                        np.testing.assert_allclose(
                            v,
                            expected[k],
                            rtol=2e-4,
                            atol=1e-8,
                            err_msg=f"{role} {arm} {seed} {k}",
                        )
                checked.append(dict(condition=role, arm=arm, seed=seed, **actual))
                print("Verified", role, arm, seed, actual["windows"], flush=True)
    if replay:
        write(ROOT / "replay.json", checked)
    export(examples, raw, forecast, sd.cpu().numpy())
    print("Exported 24 matched examples, 5,760 XYZ rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Recheck all 24 full-test scores before export",
    )
    main(parser.parse_args().replay)
