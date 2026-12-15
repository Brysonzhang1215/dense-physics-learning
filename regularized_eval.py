"""Replay locked joint selections and compare to issue #5 without pooling tests."""

import csv
from statistics import mean, stdev
import numpy as np
import torch

from axis_weights import load_selection
from regularized_train import model, ROOT
from regularized_validation import read, restore, load_trace
from run import D, check, write
from video_compare import measures, validate, METRICS
from video_score import CONDITIONS, SCORES, condition_scores
from video_train import SEEDS, SPLIT, TOLERANCES, history, paths, preflight, sha
from material_axis import TIME_SHA, COUNTS
from pathlib import Path

MODELS = ("original", "regularized", "t13", "persistence")


def forecaster(seed=42):
    """Return a predictor for [30,72] or [B,30,72] sensor readings in raw counts."""
    check(seed in SEEDS, "unknown seed")
    state = load_selection(ROOT / f"seed_{seed}" / "selected.npz")
    cfg = state["config"]
    check(
        cfg["roles_sha256"] == SPLIT
        and cfg["seed"] == seed
        and cfg["kind"] == "regularized",
        "checkpoint",
    )
    net = model().eval()
    net.load_state_dict(state["model"])
    mu, sd = state["mean"].float(), state["sd"].float()

    @torch.inference_mode()
    def predict(x):
        x = torch.as_tensor(x, device="cpu", dtype=torch.float32)
        check(
            x.ndim in (2, 3)
            and x.shape[-2:] == (30, 72)
            and x.numel()
            and torch.isfinite(x).all(),
            "expected finite histories of shape [30,72] or [B,30,72]",
        )
        y = net((x.reshape(-1, 30, 72) - mu) / sd) * sd + mu
        return y.numpy() if x.ndim == 3 else y[0].numpy()

    return predict


def table(name, rows):
    with (ROOT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def curves():
    rows = []
    for seed in SEEDS:
        old = history(f"video_{seed}")
        for row in old:
            rows.append(
                dict(
                    run="original",
                    seed=seed,
                    step=row["step"],
                    epoch=row["epoch"],
                    train_mse=row["train"]["mse"],
                    val_mse=row["val"]["mse"],
                    selected=int(row["epoch"] == old[-1]["best_epoch"]),
                )
            )
        new, best = load_trace(seed)
        for row in new:
            rows.append(
                dict(
                    run="regularized",
                    seed=seed,
                    step=row["step"],
                    epoch=row["epoch"],
                    train_mse=row["train_mse"],
                    val_mse=row["val_mse"],
                    selected=int(row["step"] == best["step"]),
                )
            )
    table("curves", rows)


def frozen():
    records = read(ROOT / "regularized_validation.json")
    checkpoints = {}
    for seed in SEEDS:
        step = load_trace(seed)[1]["step"]
        digest = sha(ROOT / f"seed_{seed}" / "selected.npz")
        check(digest == records[str(seed)]["checkpoint_sha256"], "unverified weights")
        checkpoints[str(seed)] = dict(step=step, sha256=digest)
    path = ROOT / "frozen.json"
    if path.exists():
        check(read(path) == checkpoints, "selection changed after lock")
    else:
        write(path, checkpoints)
    return checkpoints


@torch.inference_mode()
def replay():
    check(D == "cpu", "use CUDA_VISIBLE_DEVICES=''")
    locked = frozen()
    rows, _, data, mu, sd, _, _ = preflight()
    check(sha(Path("data/ms.npy")) == TIME_SHA, "timestamps changed")
    time = np.load("data/ms.npy")
    for seed in SEEDS:
        net, _, _, digest = restore(seed, "regularized", mu, sd)
        check(digest == locked[str(seed)]["sha256"], "selection")
        out = dict(
            split=SPLIT, seed=seed, sha256=digest, tolerances_sd=list(TOLERANCES)
        )
        for c in CONDITIONS:
            out[c] = condition_scores(
                net, data, rows, c, [], time.astype(np.float64), sd, mu, None
            )
            print("replayed", seed, c, out[c]["windows"], flush=True)
        write(ROOT / f"seed_{seed}" / "scores.json", out)


def get_scores(kind, seed):
    if kind == "regularized":
        folder = ROOT / f"seed_{seed}"
        rec = read(folder / "scores.json")
        check(
            rec["seed"] == seed and rec["sha256"] == sha(folder / "selected.npz"),
            "regularized replay",
        )
    else:
        name = "video" if kind == "original" else kind
        if seed is not None:
            name += f"_{seed}"
        rec = read(SCORES / (name + ".json"))
        check(rec["checkpoint"]["name"] == name, "reference")
        if seed is not None:
            check(
                rec["checkpoint"]["sha256"] == sha(paths(name)[1]), "reference weights"
            )
    check(
        rec["split"] == SPLIT and rec["tolerances_sd"] == list(TOLERANCES),
        "changed protocol",
    )
    return rec


def avg(values):
    return None if None in values else mean(values)


def compare():
    frozen()
    curves()
    base = get_scores("persistence", None)
    output, leads, paired = [], [], []
    for c in CONDITIONS:
        trials, _, windows = COUNTS[c]
        check(
            base[c]["windows"] == windows and len(base[c]["trials"]) == trials,
            "coverage",
        )
        for kind in MODELS:
            per_seed = []
            for seed in SEEDS if kind != "persistence" else [None]:
                r = get_scores(kind, seed)[c]
                validate(r, base[c])
                all_metrics, by_lead = measures(r, base[c])
                output.append(
                    dict(
                        condition=c,
                        model=kind,
                        seed=seed,
                        windows=windows,
                        **all_metrics,
                        **{k + "50": by_lead[-1][k] for k in METRICS},
                    )
                )
                per_seed.append(by_lead)
            for i in range(50):
                leads.append(
                    dict(
                        condition=c,
                        model=kind,
                        lead=i + 1,
                        **{k: avg([r[i][k] for r in per_seed]) for k in METRICS},
                    )
                )
        for seed in SEEDS:
            scores = {
                r["model"]: r
                for r in output
                if r["condition"] == c and r["seed"] == seed
            }
            for ref in ("original", "t13"):
                paired.append(
                    dict(
                        condition=c,
                        seed=seed,
                        reference=ref,
                        **{
                            "delta_" + k: scores["regularized"][k] - scores[ref][k]
                            for k in ("mse", "mse50")
                        },
                    )
                )
    table("metrics", output)
    table("leads", leads)
    table("paired", paired)
    return output, paired


def summary(rows, key):
    numbers = [row[key] for row in rows]
    return dict(
        mean=avg(numbers),
        sd=stdev(numbers) if len(numbers) > 1 and None not in numbers else None,
    )


def aggregate():
    output, paired = compare()
    results = {}
    for c in CONDITIONS:
        result = {}
        for model_name in MODELS:
            rows = [
                r for r in output if r["condition"] == c and r["model"] == model_name
            ]
            result[model_name] = {
                k: summary(rows, k) for k in (*METRICS, *(m + "50" for m in METRICS))
            }
        for ref in ("original", "t13"):
            rows = [r for r in paired if r["condition"] == c and r["reference"] == ref]
            result["versus_" + ref] = {
                k: summary(rows, k) for k in ("delta_mse", "delta_mse50")
            }
        results[c] = result
    write(ROOT / "summary.json", results)


if __name__ == "__main__":
    replay()
    aggregate()
