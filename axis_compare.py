"""Summarise the completed CPU replays. All inputs are inner validation only."""

import csv
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from axis_eval import read, curve
from axis_train import WINDOWS, results_root
from axis_metrics import paired_interval
from run import write, check

DOMINANT = "pringlesCan/0/45"


def without_top(result):
    groups = [v for k, v in result["positions"].items() if k != DOMINANT]
    check(len(groups) == 7, "group count")
    return sum(v["mse"] * v["windows"] for v in groups) / sum(
        v["windows"] for v in groups
    )


def pooled(items):
    """Average scores, never predictions, over the same seeds at each position."""
    out = {}
    for key in ("positions", "trials"):
        out[key] = {}
        for k, group in items[0][key].items():
            check(
                all(x[key][k]["windows"] == group["windows"] for x in items),
                "sampling mismatch",
            )
            out[key][k] = dict(group, mse=mean(x[key][k]["mse"] for x in items))
    return out


def table(root, name, rows):
    with (root / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(horizon=30):
    root = results_root(horizon)
    train_size, val_size = WINDOWS[horizon]
    scores = {p.stem: read(p) for p in sorted((root / "diagnostics").glob("*.json"))}
    historical = scores["reference"]
    persist = scores["persistence"]
    groups = defaultdict(dict)
    summary, matched, individual, comparison = [], [], {}, {}
    for name, r in scores.items():
        if name in ("persistence", "reference"):
            continue
        kind, seed = r["kind"], r["seed"]
        groups[kind][seed] = r
        original = "transformer_" + str(seed)
        base = scores[original]
        check(name == kind + "_" + str(seed) and r["windows"] == val_size, "coverage")
        run = root / name
        history = curve(run)
        reference = curve(root / original)
        bench = read(run / "solo.json")
        probe = read(run / "val.json")
        chosen = history[r["epoch"]]
        np.testing.assert_allclose(r["mse"], chosen["val"]["mse"], rtol=2e-4)
        np.testing.assert_allclose(history[0]["val"]["mse"], persist["mse"], rtol=2e-4)
        individual[name] = dict(
            vs_historical=paired_interval(r, historical),
            vs_matched=paired_interval(r, base),
            vs_persistence=paired_interval(r),
        )
        for row, ref in zip(history, reference):
            check(
                row["step"]
                == ref["step"]
                == ((train_size + 255) // 256) * row["epoch"],
                "steps",
            )
            matched.append(
                dict(
                    run=name,
                    epoch=row["epoch"],
                    step=row["step"],
                    train_mse=row["train"]["mse"],
                    val_mse=row["val"]["mse"],
                    baseline_val_mse=ref["val"]["mse"],
                    gain=1 - row["val"]["mse"] / ref["val"]["mse"],
                )
            )
        summary.append(
            dict(
                run=name,
                params=r["params"],
                best_epoch=r["epoch"],
                last_epoch=history[-1]["epoch"],
                train_mse=chosen["train"]["mse"],
                mse=r["mse"],
                mae=r["mae"],
                gain_persistence=r["skill"],
                gain_historical=1 - r["mse"] / historical["mse"],
                gain_matched=1 - r["mse"] / base["mse"],
                without_top=without_top(r),
                gain_without_top=1 - without_top(r) / without_top(base),
                position_wins=individual[name]["vs_matched"]["position_wins"],
                trial_wins=individual[name]["vs_matched"]["trial_wins"],
                shuffled_mse=probe["shuffled"]["mse"],
                change_r2=r["change_r2"],
                direction=r["direction_accuracy"],
                low=r["low_mse"],
                high=r["high_mse"],
                **{"tol_" + k: v for k, v in r["tolerance"].items()},
                **{"mse_" + k: v["mse"] for k, v in r["bands"].items()},
                **{"axis_" + k: v["mse"] for k, v in r["axis"].items()},
                **{
                    k: r["controls"].get(k, {}).get("mse")
                    for k in ("disable_mixing", "disable_state", "disable_both")
                },
                benchmark_windows_s=bench["windows_s"],
                peak_bytes=bench["peak_bytes"],
                fit_seconds=history[-1]["elapsed_seconds"],
            )
        )
    table(root, "comparison.csv", summary)
    table(root, "common_steps.csv", matched)
    for kind, byseed in groups.items():
        ids = sorted(byseed)
        items = [byseed[s] for s in ids]
        refs = [groups["transformer"][s] for s in ids]
        values = [x["mse"] for x in items]
        wins = sum(x["mse"] < y["mse"] for x, y in zip(items, refs))
        mse = mean(values)
        gain = 1 - mse / mean(y["mse"] for y in refs)
        comparison[kind] = dict(
            seeds=ids,
            mse=values,
            mean=mse,
            sample_sd=stdev(values) if len(ids) > 1 else None,
            seed_wins=wins,
            repeatable=ids == [42, 43, 44] and wins >= 2 and gain > 0,
            gain_persistence=1 - mse / persist["mse"],
            gain_historical=1 - mse / historical["mse"],
            gain_matched=gain,
            without_top=mean(map(without_top, items)),
            gain_without_top=1
            - mean(map(without_top, items)) / mean(map(without_top, refs)),
            positions=pooled(items)["positions"],
            vs_matched=paired_interval(pooled(items), pooled(refs)),
            vs_historical=paired_interval(pooled(items), historical),
            vs_persistence=paired_interval(pooled(items)),
        )
        print(
            kind,
            ids,
            "mean",
            round(mse, 7),
            "paired gain",
            round(gain, 4),
            "wins",
            wins,
        )
    interaction = {}
    for seed, r in groups.get("t13", {}).items():
        interaction[seed] = (
            r["mse"]
            - groups["t1"][seed]["mse"]
            - groups["t3"][seed]["mse"]
            + groups["transformer"][seed]["mse"]
        )
    write(
        root / "comparison.json",
        dict(
            excluded_in_sensitivity=DOMINANT,
            historical_without_top=without_top(historical),
            persistence_without_top=without_top(persist),
            individual=individual,
            across_seeds=comparison,
            interaction_mse=interaction,
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, choices=WINDOWS, default=30)
    compare(parser.parse_args().horizon)
