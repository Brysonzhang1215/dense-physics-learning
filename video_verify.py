"""Independent read-only verification for issue 5. Run from the repository root."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import zlib

import numpy as np


ROOT = Path("video_results")
OLD = Path("material_axis_results")
SAMPLES = {"positions": (340, 44246), "tape": (390, 50827)}
SEEDS = ["42", "43", "44"]
P = "persistence"
MODELS = ("video", "t13", P)
NAMES = [P] + [k + "_" + s for k in MODELS[:2] for s in SEEDS]
METRICS = ["mse", "accuracy_005_pct", "accuracy_010_pct", "skill_pct"]
SPLIT = "87d20d405a3ed0639bd52658a077d70dc4f1c729b406a23a0181098a7690788c"
EXAMPLES = "7cd83484ccd814ba396ad552a41f741c183a6ce9f9341c4c7eaad74b978efa26"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def match(value, truth, note=""):
    if truth is None or np.isnan(truth):
        assert value is None or value == "", (note, value, truth)
    else:
        assert math.isfinite(float(value)) and math.isclose(
            float(value), float(truth), rel_tol=2e-10, abs_tol=1e-12
        ), (note, value, truth)


def table(name, columns, count, root=ROOT):
    with (root / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    result = {tuple(x[k] for k in columns.split()): x for x in rows}
    assert len(rows) == len(result) == count, (name, len(rows), len(result), count)
    return result


def stats(x):
    x = np.asarray(x, float)
    return dict(mean=x.mean(), sd=np.std(x, ddof=1) if len(x) > 1 else None)


def png(path):
    # Check the PNG structure, data integrity and minimum reading size.
    b = path.read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n" and b[12:16] == b"IHDR"
    w, h = (int.from_bytes(b[i : i + 4], "big") for i in (16, 20))
    assert w >= 1000 and h >= 500 and len(b) > 10000, (path, w, h, len(b))
    i = 8
    while i < len(b):
        j = i + 8 + int.from_bytes(b[i : i + 4], "big")
        assert zlib.crc32(b[i + 4 : j]) == int.from_bytes(b[j : j + 4], "big"), path
        i = j + 4
    assert i == len(b) and b[-8:-4] == b"IEND", path


def baseline(condition, base, ids, manifest):
    """Recompute persistence from raw observations and the issue 4 scaler."""
    raw = np.load("data/raw.npy", mmap_mode="r")
    time = np.load("data/ms.npy", mmap_mode="r")
    with np.load(OLD / "material_t13.npz") as f:
        mu, sd = f["mean"].astype(np.float32), f["sd"].astype(np.float32)
    ticks = []
    sums = np.zeros((3, 50))
    for trial in ids:
        t = manifest[trial]
        n = t["n"] - 79
        ix = t["start"] + 29 + np.arange(n)
        delta = np.arange(1, 51)
        stamps = time[ix[:, None] + delta] - time[ix, None]
        ticks.append(stamps)
        block = raw[t["start"] : t["start"] + t["n"]]
        data = (block - mu) / sd
        forecast = np.lib.stride_tricks.sliding_window_view(data[30:], 50, axis=0)
        errors = np.abs(forecast - data[29 : 29 + n, :, None])
        sums[0] += (errors.astype(np.float64) ** 2).sum((0, 1))
        sums[1] += (errors <= 0.05).sum((0, 1))
        sums[2] += (errors <= 0.10).sum((0, 1))
    np.testing.assert_allclose(
        np.median(np.concatenate(ticks), 0), base["median_ms"], atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(sums[0], base["sse"], rtol=1e-11)
    np.testing.assert_array_equal(sums[1:], [base["hits005"], base["hits010"]])
    print(condition, "independent persistence replay, both tolerances and timing OK")


def reconstruct(rec, base, nwin, expected):
    assert rec["windows"] == nwin
    assert rec["median_ms"] == base["median_ms"] and min(np.diff(rec["median_ms"])) > 0
    assert {t["trial"]: t["windows"] for t in rec["trials"]} == expected
    assert len(rec["trials"]) == len(expected)
    s, h, w, b = map(
        np.asarray, (rec["sse"], rec["hits005"], rec["hits010"], base["sse"])
    )
    assert all(x.shape == (50,) and np.isfinite(x).all() for x in (s, h, w, b))
    assert np.all(
        (s >= 0)
        & (h >= 0)
        & (h <= w)
        & (w <= nwin * 72)
        & (h == np.floor(h))
        & (w == np.floor(w))
    )
    for k in ("hits005", "hits010", "sse", "sse50"):
        exact = math.fsum(t[k] for t in rec["trials"])
        match(exact, s[-1] if k == "sse50" else math.fsum(rec[k]), k)
    # 51 rows, row zero pools all leads, rows 1 through 50 are per lead.
    triplets = np.stack([s, h, w, b], axis=1)
    totals = np.vstack((triplets.sum(axis=0), triplets))
    means = totals / (nwin * 72)
    means[0] /= 50
    means[:, 1:3] *= 100
    zero = means[:, 3] == 0
    means[:, 3] = 100 * (
        1 - np.divide(means[:, 0], means[:, 3], out=np.full(51, np.nan), where=~zero)
    )
    return means


def traces(gallery, records, manifest, partial):
    rows = table("trajectories", "id axis frame", 24 * 80 * 3)
    raw = (
        np.load("data/raw.npy", mmap_mode="r")
        if Path("data/raw.npy").exists()
        else None
    )
    images = set()
    for c, prefix in zip(SAMPLES, "AB"):
        picks = [e for e in gallery if e["condition"] == c]
        assert [e["id"] for e in picks] == [f"{prefix}{i:02}" for i in range(1, 13)]
        assert (
            len(set(e["trial"] for e in picks))
            == len({(e["x"], e["y"]) for e in picks})
            == 12
        )
        assert len({e["taxel"] for e in picks}) == 11
        assert [e["group"] for e in picks] == ["low"] * 4 + ["typical"] * 4 + [
            "high"
        ] * 4
        folder = ROOT / c
        for e in picks:
            key = e["id"]
            trial = manifest[e["trial"]]
            i = e["start"]
            j = (e["taxel"] - 1) * 3
            assert (
                i == trial["start"] + e["start_in_trial"]
                and trial["start"] <= i <= trial["start"] + trial["n"] - 80
            )
            actual = np.asarray(records[P][c]["traces"][key]["actual"])
            assert actual.shape == (80, 3)
            if raw is not None:
                np.testing.assert_array_equal(actual, raw[i : i + 80, j : j + 3])
            forecasts = {
                k: np.asarray(
                    records[k + "_42" if k != P else k][c]["traces"][key]["forecast"]
                )
                for k in MODELS
            }
            assert all(x.shape == (50, 3) for x in forecasts.values())
            np.testing.assert_array_equal(forecasts[P], np.tile(actual[29], (50, 1)))
            for axis_index, a in enumerate("XYZ"):
                for idx in range(80):
                    row = rows[key, a, str(idx - 29)]
                    match(row["actual"], actual[idx, axis_index], key)
                    for k in MODELS:
                        match(
                            row[k],
                            forecasts[k][idx - 30, axis_index] if idx >= 30 else None,
                            (key, a, idx, k),
                        )
            images.add(folder / (key + ".png"))
        if not partial:
            images.update(folder / f"{x}.png" for x in ("accuracy", "skill"))
            assert set(folder.glob("*.png")) == {
                x for x in images if x.parent == folder
            }
            if (folder / "README.md").exists():
                text = (folder / "README.md").read_text()
                assert all(f"]({x.name})" in text for x in images if x.parent == folder)
    if not partial:
        images.add(ROOT / "learning.png")
    for path in images:
        png(path)
    assert len({digest(x) for x in images}) == len(images)
    print(
        "Verified 24 trajectories, 5,760 XYZ/frame rows against saved readings and seed 42 forecasts,",
        len(images),
        "distinct valid PNGs",
    )


def tables(c, records, values, ids, summary, files):
    nt, n = SAMPLES[c]
    assert (summary["windows"], summary["trials"]) == (n, nt)
    base = records[P][c]
    zero = np.flatnonzero(np.asarray(base["sse"]) == 0) + 1
    assert list(zero) == summary["undefined"]
    match(summary["median_ms50"], base["median_ms"][-1])
    trialsets = {
        name: {t["trial"]: t for t in rec[c]["trials"]} for name, rec in records.items()
    }
    diffs = []
    wins = dict.fromkeys(MODELS[:2], 0)
    for trial, windows in ids.items():
        row = files["trials"][c, trial]
        match(row["windows"], windows)
        for tag, factor in [("", 50), ("50", 1)]:
            expected = {}
            for k in MODELS:
                names = [k] if k == P else [k + "_" + s for s in SEEDS]
                expected[k] = np.mean(
                    [trialsets[name][trial]["sse" + tag] for name in names]
                ) / (factor * windows * 72)
                match(row[k + "_mse" + tag], expected[k], (c, trial, tag, k))
            diff = expected["video"] - expected["t13"]
            match(row["delta_mse" + tag], diff)
            if not tag:
                diffs.append(diff)
                for k in wins:
                    wins[k] += int(expected[k] < expected[P])
    assert (
        wins == summary["wins"]
        and sum(x < 0 for x in diffs) == summary["joint_beats_t13"]
    )
    for k in MODELS:
        runs = [
            (s, values[k + "_" + s if s else k]) for s in (SEEDS if k != P else [""])
        ]
        for s, a in runs:
            overall = files["metrics"][c, k, s]
            match(overall["windows"], n)
            match(overall["zero_denominator"], int(np.isnan(a[0, 3])))
            for i, key in enumerate(METRICS):
                match(overall[key], a[0, i])
                match(overall[key + "50"], a[50, i])
            for lead in range(1, 51):
                row = files["leads_by_seed"][c, k, s, str(lead)]
                match(row["median_ms"], base["median_ms"][lead - 1])
                match(row["windows"], n)
                match(row["zero_denominator"], int(lead in zero))
                for i, key in enumerate(METRICS):
                    match(row[key], a[lead, i], (c, k, s, lead, key))
        vectors = np.stack([a for s, a in runs])
        for i, key in enumerate(METRICS):
            for tag, lead in [("", 0), ("50", 50)]:
                for stat, v in stats(vectors[:, lead, i]).items():
                    match(summary[k][key + tag][stat], v, (c, k, key, stat))
        for lead in range(1, 51):
            row = files["leads"][c, k, str(lead)]
            match(row["median_ms"], base["median_ms"][lead - 1])
            match(row["windows"], n)
            match(row["zero_denominator"], int(lead in zero))
            for i, key in enumerate(METRICS):
                aggregate = stats(vectors[:, lead, i])
                match(row[key], aggregate["mean"])
                match(row[key + "_sd"], aggregate["sd"])
    for tag, lead in [("", 0), ("50", 50)]:
        delta = [
            values["video_" + s][lead, 0] - values["t13_" + s][lead, 0] for s in SEEDS
        ]
        for s, d in zip(SEEDS, delta):
            match(files["paired"][c, s]["delta_mse" + tag], d)
        for stat, v in stats(delta).items():
            match(summary["delta_mse" + tag][stat], v)
        print(c, "overall" if not tag else "lead 50", "Δ", stats(delta))


def main():
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Check available scores and trajectories before all seeds finish",
    )
    partial = parser.parse_args().partial
    assert digest(ROOT / "examples.json") == EXAMPLES
    gallery = json.loads((ROOT / "examples.json").read_text())
    manifest = {
        t["id"]: t for t in json.loads(Path("results/manifest.json").read_text())
    }
    ids4 = table("trials", "condition trial", 730, OLD)
    leads4 = table("leads", "condition lead", 100, OLD)
    records = {}
    for name in NAMES:
        path = ROOT / "scores" / f"{name}.json"
        if partial and not path.is_file():
            continue
        rec = json.loads(path.read_text())
        assert rec["split"] == SPLIT and rec["examples_sha256"] == EXAMPLES
        assert rec["tolerances_sd"] == [0.05, 0.1] and rec["checkpoint"]["name"] == name
        if name != P:
            path = (
                OLD / "material_t13.npz"
                if name == "t13_42"
                else ROOT / name / "selected.npz"
            )
            assert digest(path) == rec["checkpoint"]["sha256"]
            assert rec["checkpoint"]["params"] == (
                129344 if name.startswith("video") else 16356
            )
        records[name] = rec
    if not partial:
        files = {
            name: table(name, columns, count)
            for name, columns, count in [
                ("leads", "condition model lead", 300),
                ("metrics", "condition model seed", 14),
                ("leads_by_seed", "condition model seed lead", 700),
                ("paired", "condition seed", 6),
                ("trials", "condition trial", 730),
                ("compute", "name", 6),
            ]
        }
        for (name,), row in files["compute"].items():
            assert row == {k: str(v) for k, v in records[name]["checkpoint"].items()}
        report = json.loads((ROOT / "summary.json").read_text())
        assert set(report) == set(SAMPLES)
    for c, (nt, n) in SAMPLES.items():
        ids = {key[1]: int(r["windows"]) for key, r in ids4.items() if key[0] == c}
        assert len(ids) == nt and sum(ids.values()) == n
        assert all(manifest[t]["n"] - 79 == m for t, m in ids.items())
        if Path("data/raw.npy").exists() and Path("data/ms.npy").exists():
            baseline(c, records[P][c], ids, manifest)
        values = {
            name: reconstruct(rec[c], records[P][c], n, ids)
            for name, rec in records.items()
        }
        for name, prefix in [(P, P), ("t13_42", "model")]:
            for key, index in [("mse", 0), ("accuracy_pct", 2)]:
                actual = [
                    float(leads4[c, str(lead)][prefix + "_" + key])
                    for lead in range(1, 51)
                ]
                np.testing.assert_allclose(
                    actual, values[name][1:, index], rtol=2e-5, atol=1e-5
                )
        if not partial:
            tables(c, records, values, ids, report[c], files)
    traces(gallery, records, manifest, partial)
    print(
        "OK",
        len(records),
        "predictors, both conditions",
        "(partial)" if partial else "and all final tables",
    )


if __name__ == "__main__":
    main()
