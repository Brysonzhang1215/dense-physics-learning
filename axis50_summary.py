"""Aggregate the 22 selected fits by architecture on common windows and seeds."""

from statistics import mean, stdev

import numpy as np
from axis_compare import pooled, table, without_top
from axis_eval import read, curve
from axis_metrics import paired_interval
from axis_train import COUNTS50, results_root
from run import check, write

ROOT = results_root(50)
SEEDS = [42, 43, 44]


def selected(kind, source="diagnostics", seeds=None):
    if seeds is None:
        seeds = [42] if kind == "shared" else SEEDS
    return [read(ROOT / source / f"{kind}_{s}.json") for s in seeds]


def aggregate(records):
    """Use mean squared errors of independent fits, with no ensembling."""

    def avg(key):
        return mean(r[key] for r in records)

    return dict(
        mse=avg("mse"),
        mae=avg("mae"),
        change_r2=avg("change_r2"),
        direction=avg("direction_accuracy"),
        lead50=mean(r["lead_mse"][-1] for r in records),
        without_can=mean(without_top(r) for r in records),
        **{
            f"mse_{key}": mean(r["lead_ranges"][key]["mse"] for r in records)
            for key in ("1-30", "31-50")
        },
        **{
            f"band_{key}": mean(r["bands"][key]["mse"] for r in records)
            for key in records[0]["bands"]
        },
        **{
            f"mse_{key}": mean(r["subsets"][key]["mse"] for r in records)
            for key in (
                "low",
                "high",
                "abrupt",
                "gradual",
                "high_offset",
                "ordinary_offset",
            )
        },
        **{
            f"tol_{t}": mean(r["tolerance"][t] for r in records)
            for t in records[0]["tolerance"]
        },
    )


def gain(x, y, key="mse"):
    return 1 - x[key] / y[key]


def summarize():
    channels = read(ROOT / "channels.json")["scores"]
    persistence = aggregate([read(ROOT / "diagnostics/persistence.json")])
    ref = aggregate([read(ROOT / "diagnostics/reference.json")])
    output = []
    details = {}
    selection = read(ROOT / "comparison.json")["across_seeds"]
    for kind, params in COUNTS50.items():
        runs = selected(kind)
        seeds = [r["seed"] for r in runs]
        old = selected(kind, "rollout")
        baseline = selected("transformer", seeds=seeds)
        a, b, c = map(aggregate, (runs, old, baseline))
        check(
            all(r["kind"] == kind and r["params"] == params for r in runs),
            "wrong model",
        )
        check(all(r["windows"] == 17033 for r in runs + old + baseline), "coverage")
        check([r["seed"] for r in old] == seeds, "unpaired seeds")
        summary = selection[kind]
        np.testing.assert_allclose(a["mse"], summary["mean"])
        interval = paired_interval(pooled(runs), pooled(old))
        vs_matched = summary["vs_matched"]
        names = [f"{kind}_{s}" for s in seeds]
        histories = [curve(ROOT / name) for name in names]
        for name, h in zip(names, histories):
            check(h[-1]["epoch"] >= 10, "incomplete training")
            check(
                (ROOT / f"{name}_fit.log")
                .read_text()
                .strip()
                .endswith("COMPLETE " + name),
                "missing replay",
            )
        details[kind] = dict(
            direct=a,
            rolled=b,
            vs_rollout=interval,
            matched=c,
            disabled={
                k: mean(r["controls"][k]["mse"] for r in runs)
                for k in runs[0]["controls"]
            },
        )
        output.append(
            dict(
                kind=kind,
                params=params,
                seeds=len(runs),
                **a,
                sd=stdev(r["mse"] for r in runs) if len(runs) > 1 else None,
                gain_persistence=gain(a, persistence),
                gain_historical=gain(a, ref),
                gain_matched=gain(a, c),
                gain_matched_early=gain(a, c, "mse_1-30"),
                gain_matched_late=gain(a, c, "mse_31-50"),
                gain_matched_50=gain(a, c, "lead50"),
                paired_wins=summary["seed_wins"],
                position_wins=vs_matched["position_wins"],
                trials_won=vs_matched["trial_wins"],
                low_95=vs_matched["bootstrap_position_95"][0],
                high_95=vs_matched["bootstrap_position_95"][1],
                gain_without_can=gain(a, c, "without_can"),
                gain_without_12Y=1
                - mean(channels[n]["without_12Y"] for n in names)
                / mean(channels[f"transformer_{s}"]["without_12Y"] for s in seeds),
                mean_raw_rmse=mean(channels[n]["raw_rmse"] for n in names),
                epoch10=mean(h[10]["val"]["mse"] for h in histories),
                rolled_mse=b["mse"],
                gain_vs_rollout=gain(a, b),
                gain_vs_rollout_early=gain(a, b, "mse_1-30"),
                gain_vs_rollout_late=gain(a, b, "mse_31-50"),
            )
        )
    table(ROOT, "summary.csv", output)
    write(
        ROOT / "summary.json",
        dict(
            models=details,
            persistence=persistence,
            reference=ref,
            combined_vs_t1=paired_interval(
                pooled(selected("t13")), pooled(selected("t1"))
            ),
            combined_vs_t3=paired_interval(
                pooled(selected("t13")), pooled(selected("t3"))
            ),
        ),
    )


if __name__ == "__main__":
    summarize()
