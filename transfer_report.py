"""Audit measured forecasts and rebuild comparisons and frozen trajectories."""

import csv
import argparse
from statistics import mean, stdev

import numpy as np
from run import check, write
from transfer_score import (
    MODELS,
    CONDITIONS,
    ROOT,
    SEEDS,
    freeze,
    history_examples,
    read,
)
from video_compare import METRICS, measures
from video_score import SCORES
from video_train import SPLIT, TOLERANCES, paths, sha


def table(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reference(name):
    r = read(SCORES / f"{name}.json")
    check(
        r["split"] == SPLIT
        and r["tolerances_sd"] == list(TOLERANCES)
        and r["checkpoint"]["name"] == name,
        "wrong reference",
    )
    if name != "persistence":
        check(
            sha(paths(name)[1]) == r["checkpoint"]["sha256"], "wrong reference weights"
        )
    return r


def match(r, b):
    check(
        r["windows"] == b["windows"]
        and [(a["trial"], a["windows"]) for a in r["trials"]]
        == [(a["trial"], a["windows"]) for a in b["trials"]],
        "unmatched trials",
    )
    check(sum(a["windows"] for a in r["trials"]) == r["windows"], "wrong windows")
    np.testing.assert_allclose(
        sum(a["sse"] for a in r["trials"]), sum(r["sse"]), rtol=1e-10
    )
    np.testing.assert_allclose(
        sum(a["sse50"] for a in r["trials"]), r["sse"][-1], rtol=1e-10
    )


def describe(values):
    return dict(
        mean=None if None in values else mean(values),
        sd=stdev(values) if len(values) > 1 and None not in values else None,
    )


def report():
    locked = freeze()
    print("Primary by validation", locked["primary"])
    overall, paired, leads, summary = [], [], [], {}
    trials = []
    for c in CONDITIONS:
        baseline = reference("persistence")[c]
        records = []
        for seed in SEEDS:
            t = reference(f"t13_{seed}")[c]
            available = read(ROOT / "scores" / f"{c}_{seed}.json")
            check(set(available) == set(MODELS), "missing candidate")
            records.append((available[locked["primary"]]["trials"], t["trials"]))
            for model, r in dict(t13=t, **available, persistence=baseline).items():
                if model == "persistence" and seed != 42:
                    continue
                match(r, baseline)
                all_leads, per = measures(r, baseline)
                common = dict(
                    condition=c,
                    model=model,
                    seed=seed if model != "persistence" else None,
                )
                overall.append(
                    dict(
                        **common,
                        windows=r["windows"],
                        **all_leads,
                        **{k + "50": per[-1][k] for k in METRICS},
                    )
                )
                leads.extend(dict(**common, lead=i + 1, **v) for i, v in enumerate(per))
        a, b = (
            np.mean([[t["sse"] for t in pair[j]] for pair in records], axis=0)
            for j in range(2)
        )
        for i, t in enumerate(baseline["trials"]):
            divisor = t["windows"] * 50 * 72
            trials.append(
                dict(
                    condition=c,
                    trial=t["trial"],
                    windows=t["windows"],
                    transformer_mse=a[i] / divisor,
                    t13_mse=b[i] / divisor,
                    delta_mse=(a[i] - b[i]) / divisor,
                )
            )
        summary[c] = {}
        for model in ("persistence", "t13", *MODELS):
            group = [r for r in overall if r["condition"] == c and r["model"] == model]
            d = {
                k: describe([r[k] for r in group])
                for k in (*METRICS, *(m + "50" for m in METRICS))
            }
            if model in MODELS:
                for r in group:
                    t = next(
                        x
                        for x in overall
                        if x["condition"] == c
                        and x["model"] == "t13"
                        and x["seed"] == r["seed"]
                    )
                    paired.append(
                        dict(
                            condition=c,
                            model=model,
                            seed=r["seed"],
                            delta_mse=r["mse"] - t["mse"],
                            delta_mse50=r["mse50"] - t["mse50"],
                        )
                    )
                for k in ("delta_mse", "delta_mse50"):
                    d[k] = describe(
                        [
                            r[k]
                            for r in paired
                            if r["condition"] == c and r["model"] == model
                        ]
                    )
            summary[c][model] = d
            print(
                c,
                model,
                *[
                    round(d[k]["mean"], 7)
                    for k in ("mse", "mse50", "accuracy_005_pct", "skill_pct")
                ],
            )
    table("trials.csv", trials)
    table("metrics.csv", overall)
    table("paired.csv", paired)
    table("leads.csv", leads)
    write(ROOT / "summary.json", summary)
    return summary


def trajectories(kind):
    examples = history_examples()
    previous = reference("t13_42")
    pers = reference("persistence")
    rows = []
    for c in CONDITIONS:
        scores = read(ROOT / "scores" / f"{c}_42.json")[kind]
        for e in examples:
            if e["condition"] != c:
                continue
            name = e["id"]
            p = pers[c]["traces"][name]
            true = np.array(p["actual"])
            check(true.shape == (80, 3), "target")
            readers = dict(
                transformer=scores["traces"][name],
                t13=previous[c]["traces"][name],
                persistence=p,
            )
            np.testing.assert_array_equal(
                p["forecast"], np.repeat(true[29:30], 50, axis=0)
            )
            for a, axis in enumerate("XYZ"):
                for i in range(80):
                    rows.append(
                        dict(
                            id=name,
                            axis=axis,
                            frame=i - 29,
                            actual=true[i, a],
                            **{
                                k: None if i < 30 else trace["forecast"][i - 30][a]
                                for k, trace in readers.items()
                            },
                        )
                    )
    check(len(rows) == 5760, "gallery size")
    table("trajectories.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery", choices=MODELS)
    args = parser.parse_args()
    results = report()
    if args.gallery:
        trajectories(args.gallery)
