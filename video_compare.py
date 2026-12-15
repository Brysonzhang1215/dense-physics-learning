"""Pair forecasts on the same held-out windows and emit the two independent reports."""

import csv
import json
from statistics import mean, stdev

import numpy as np

from run import check, write
from video_examples import EXAMPLES
from video_score import CONDITIONS, EXAMPLE_SHA, SCORES, PERSISTENCE
from video_train import NAMES, SEEDS, ROOT, ORIGINAL, SPLIT, TOLERANCES, paths, sha

MODELS = ("video", "t13", PERSISTENCE)
METRICS = ("mse", "accuracy_005_pct", "accuracy_010_pct", "skill_pct")


def save_table(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rates(sse, base, hits, wide, n):
    return dict(
        mse=sse / n,
        accuracy_005_pct=100 * hits / n,
        accuracy_010_pct=100 * wide / n,
        skill_pct=None if base == 0 else 100 * (1 - sse / base),
        zero_denominator=int(base == 0),
    )


def measures(r, base):
    """Compute ratios after summing errors, never average per-lead skill."""
    n = r["windows"] * 72
    e, b, h, w = (
        np.asarray(x) for x in (r["sse"], base["sse"], r["hits005"], r["hits010"])
    )
    check(
        all(x.shape == (50,) and np.isfinite(x).all() for x in (e, b, h, w)),
        "lead shape",
    )
    check(
        ((e >= 0) & (b >= 0) & (h >= 0) & (w >= h) & (w <= n)).all(), "invalid scores"
    )
    leads = [rates(*z, n) for z in zip(e, b, h, w)]
    total = rates(e.sum(), b.sum(), h.sum(), w.sum(), n * 50)
    return total, leads


def validate(r, base):
    check(
        r["median_ms"] == base["median_ms"] and r["windows"] == base["windows"],
        "timing or count mismatch",
    )
    trials = r["trials"]
    check(
        [(x["trial"], x["windows"]) for x in trials]
        == [(x["trial"], x["windows"]) for x in base["trials"]],
        "trial order",
    )
    check(len({x["trial"] for x in trials}) == len(trials), "duplicate grasp")
    check(sum(x["windows"] for x in trials) == r["windows"], "incomplete windows")
    for key in ("sse", "hits005", "hits010"):
        np.testing.assert_allclose(sum(t[key] for t in trials), sum(r[key]), rtol=1e-10)
    np.testing.assert_allclose(
        sum(t["sse50"] for t in trials), r["sse"][-1], rtol=1e-10
    )


def prior_check(name, condition, r):
    """Compare both the old tolerance and MSE for all leads against archived #4."""
    key = "model" if name == "t13_42" else "persistence"
    with (ORIGINAL / "leads.csv").open() as f:
        rows = [x for x in csv.DictReader(f) if x["condition"] == condition]
    check([int(x["lead"]) for x in rows] == list(range(1, 51)), "historical leads")
    for k, col in (("mse", key + "_mse"), ("accuracy_010_pct", key + "_accuracy_pct")):
        np.testing.assert_allclose(
            [x[k] for x in r], [float(y[col]) for y in rows], rtol=2e-5, atol=1e-5
        )


def paired(rows):
    pairs = []
    for seed in SEEDS:
        by = {r["model"]: r for r in rows if r["seed"] == seed}
        pairs.append(
            dict(
                condition=by["video"]["condition"],
                seed=seed,
                **{
                    "delta_" + key: by["video"][key] - by["t13"][key]
                    for key in ("mse", "mse50")
                },
            )
        )
    return pairs


def trajectories(records, examples):
    rows = []
    for ex in examples:
        c, key = ex["condition"], ex["id"]
        traces = {
            model: records[name][c]["traces"][key]
            for model, name in zip(MODELS, ("video_42", "t13_42", PERSISTENCE))
        }
        actual = np.asarray(traces[PERSISTENCE]["actual"])
        check(actual.shape == (80, 3) and np.isfinite(actual).all(), "trace shape")
        for model in MODELS:
            v = np.asarray(traces[model]["forecast"])
            check(v.shape == (50, 3) and np.isfinite(v).all(), "forecast trace")
        np.testing.assert_array_equal(
            traces[PERSISTENCE]["forecast"], np.repeat(actual[29:30], 50, axis=0)
        )
        for a, axis in enumerate("XYZ"):
            for i in range(80):
                rows.append(
                    dict(
                        id=key,
                        axis=axis,
                        frame=i - 29,
                        actual=actual[i, a],
                        **{
                            k: None if i < 30 else v["forecast"][i - 30][a]
                            for k, v in traces.items()
                        },
                    )
                )
    return rows


def trial_comparison(c, results):
    trials = results[PERSISTENCE]["trials"]
    out = []
    for i, trial in enumerate(trials):
        n = trial["windows"] * 72
        v = dict(condition=c, trial=trial["trial"], windows=trial["windows"])
        for k in MODELS:
            names = [k] if k == PERSISTENCE else [f"{k}_{s}" for s in SEEDS]
            for metric, div in [("sse", 50), ("sse50", 1)]:
                v[k + "_" + metric.replace("sse", "mse")] = mean(
                    results[name]["trials"][i][metric] for name in names
                ) / (n * div)
        v["delta_mse"] = v["video_mse"] - v["t13_mse"]
        v["delta_mse50"] = v["video_mse50"] - v["t13_mse50"]
        out.append(v)
    return out


def compare():
    records = {}
    for name in (PERSISTENCE, *NAMES):
        data = json.loads((SCORES / (name + ".json")).read_text())
        check(
            data["split"] == SPLIT
            and data["checkpoint"]["name"] == name
            and data["examples_sha256"] == EXAMPLE_SHA
            and data["tolerances_sd"] == list(TOLERANCES),
            "incompatible score",
        )
        if name != PERSISTENCE:
            check(sha(paths(name)[1]) == data["checkpoint"]["sha256"], "model changed")
        records[name] = data
    check(sha(EXAMPLES) == EXAMPLE_SHA, "sample file")
    examples = json.loads(EXAMPLES.read_text())
    leads, by_seed, overall, pairs, trials = [], [], [], [], []
    report = {}
    for c in CONDITIONS:
        selected = {name: rec[c] for name, rec in records.items()}
        base = selected[PERSISTENCE]
        runs = []
        for name, r in selected.items():
            validate(r, base)
            total, per = measures(r, base)
            if name in (PERSISTENCE, "t13_42"):
                prior_check(name, c, per)
            k = name.split("_")[0]
            s = int(name.split("_")[1]) if name != PERSISTENCE else None
            runs.append(
                dict(
                    condition=c,
                    model=k,
                    seed=s,
                    windows=r["windows"],
                    **total,
                    **{key + "50": per[-1][key] for key in METRICS},
                )
            )
            by_seed.extend(
                dict(
                    condition=c,
                    model=k,
                    seed=s,
                    lead=i + 1,
                    windows=r["windows"],
                    median_ms=r["median_ms"][i],
                    **v,
                )
                for i, v in enumerate(per)
            )
        paired_rows = paired(runs)
        pairs.extend(paired_rows)
        overall.extend(runs)
        trial_rows = trial_comparison(c, selected)
        trials.extend(trial_rows)
        summary = dict(
            windows=base["windows"],
            trials=len(base["trials"]),
            wins={
                k: sum(r[k + "_mse"] < r["persistence_mse"] for r in trial_rows)
                for k in ("video", "t13")
            },
            joint_beats_t13=sum(r["delta_mse"] < 0 for r in trial_rows),
            median_ms50=base["median_ms"][-1],
            undefined=[i + 1 for i, x in enumerate(base["sse"]) if x == 0],
        )
        for metric in ("mse", "mse50"):
            values = [r["delta_" + metric] for r in paired_rows]
            summary["delta_" + metric] = dict(mean=mean(values), sd=stdev(values))
        for k in MODELS:
            scores = [x for x in runs if x["model"] == k]
            summary[k] = {}
            for key in METRICS + tuple(q + "50" for q in METRICS):
                values = [s[key] for s in scores]
                summary[k][key] = dict(
                    mean=mean(values) if None not in values else None,
                    sd=stdev(values)
                    if None not in values and len(values) > 1
                    else None,
                )
            for i in range(1, 51):
                group = [
                    x
                    for x in by_seed
                    if x["condition"] == c and x["model"] == k and x["lead"] == i
                ]
                check(len(group) == len(scores), "missing seed")
                row = group[0].copy()
                del row["seed"]
                for key in METRICS:
                    values = [r[key] for r in group]
                    row[key] = None if None in values else mean(values)
                    row[key + "_sd"] = (
                        None if None in values or len(group) == 1 else stdev(values)
                    )
                leads.append(row)
            for key in ("mse", "mse50"):
                trial_mean = np.average(
                    [r[k + "_" + key] for r in trial_rows],
                    weights=[r["windows"] for r in trial_rows],
                )
                np.testing.assert_allclose(
                    summary[k][key]["mean"], trial_mean, rtol=1e-10
                )
        report[c] = summary
    save_table("leads.csv", leads)
    save_table("leads_by_seed.csv", by_seed)
    save_table("metrics.csv", overall)
    save_table("paired.csv", pairs)
    save_table("trials.csv", trials)
    save_table("trajectories.csv", trajectories(records, examples))
    save_table("compute.csv", [records[name]["checkpoint"] for name in NAMES])
    write(ROOT / "summary.json", report)


if __name__ == "__main__":
    compare()
