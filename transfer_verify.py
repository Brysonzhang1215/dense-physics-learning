"""CPU verification of the selected Transformer and its raw-count gallery."""

import csv
import numpy as np
from run import D, check, write
from transfer_score import (
    ROOT,
    CONDITIONS,
    SEEDS,
    freeze,
    read,
    history_examples,
    restore,
)
from video_score import condition_scores
from video_train import preflight
from transfer_report import reference


def verify():
    check(D == "cpu", "disable CUDA for CPU verification")
    locked = freeze()
    kind = locked["primary"]
    rows, _, data, mu, sd, _, _ = preflight()
    ticks = np.load("data/ms.npy").astype(np.float64)
    raw = np.load("data/raw.npy", mmap_mode="r")
    examples = history_examples()
    diagnostics = []
    with (ROOT / "trajectories.csv").open() as f:
        indices = {(r["id"], r["axis"], int(r["frame"])): r for r in csv.DictReader(f)}
    check(len(indices) == 24 * 80 * 3, "trajectory coverage")
    orig = reference("t13_42")
    base = reference("persistence")
    for seed in SEEDS:
        model = restore(kind, seed, "cpu", mu, sd)
        for c in CONDITIONS:
            old = read(ROOT / "scores" / f"{c}_{seed}.json")[kind]
            got = condition_scores(
                model, data, rows, c, examples if seed == 42 else [], ticks, sd, mu, raw
            )
            n = got["windows"]
            check(n == old["windows"], "population")
            np.testing.assert_allclose(got["sse"], old["sse"], rtol=2e-4)
            np.testing.assert_allclose(
                got["median_ms"], base[c]["median_ms"], rtol=1.0e-7
            )
            mse = sum(got["sse"]) / (n * 3600)
            b = reference(f"t13_{seed}")[c]
            check(
                sum(got["sse"]) < sum(b["sse"]) and got["sse"][-1] < b["sse"][-1],
                "unconfirmed win",
            )
            acc = {}
            for key in ("hits005", "hits010"):
                delta = sum(got[key]) - sum(old[key])
                check(abs(delta) / (n * 3600) < 1e-5, "tolerance replay")
                acc[key + "_delta"] = int(delta)
            diagnostics.append(
                dict(
                    condition=c,
                    seed=seed,
                    cpu_mse=mse,
                    gpu_mse=sum(old["sse"]) / (n * 3600),
                    cpu_frame50_mse=got["sse"][-1] / (n * 72),
                    max_lead_mse_difference=float(
                        np.max(np.abs(np.subtract(got["sse"], old["sse"])))
                    )
                    / (n * 72),
                    **acc,
                )
            )
            print(c, seed, mse, acc, flush=True)
            if seed != 42:
                continue
            for ex in examples:
                if ex["condition"] != c:
                    continue
                name = ex["id"]
                j = (ex["taxel"] - 1) * 3
                truth = raw[ex["start"] : ex["start"] + 80, j : j + 3]
                for axis, label in enumerate("XYZ"):
                    series = [indices[name, label, i - 29] for i in range(80)]
                    np.testing.assert_array_equal(
                        [float(x["actual"]) for x in series], truth[:, axis]
                    )
                    for key, rec in [
                        ("transformer", got),
                        ("t13", orig[c]),
                        ("persistence", base[c]),
                    ]:
                        check(
                            all(x[key] == "" for x in series[:30]),
                            "forecast in history",
                        )
                        np.testing.assert_allclose(
                            [float(x[key]) for x in series[30:]],
                            np.array(rec["traces"][name]["forecast"])[:, axis],
                            atol=0.05,
                            rtol=2e-6,
                        )
    write(ROOT / "cpu_replay.json", diagnostics)
    print("Verified all 24 XYZ examples and six test replays.", flush=True)


if __name__ == "__main__":
    verify()
