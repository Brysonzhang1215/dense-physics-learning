"""Score one frozen 30→30 material model, keeping all transfer conditions separate."""

import csv
from collections import defaultdict

import numpy as np
import torch

from run import batch, check, write

TOLERANCE = 0.1  # Proxy in training SD per channel, not a calibrated noise floor.
CONDITIONS = ("wood", "paper", "tape_familiar", "metal")
EXAMPLES = {"typical": 0.50, "high_change": 0.95}
H = 30
C = 72
LEADS = np.arange(1, H + 1)


def _table(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _scores(sums, windows):
    """Pool counts and squared errors before forming any percentages."""
    hits, hits_last, sse, sse_last = sums
    n = windows * C * (H if sums.ndim == 2 else 1)
    denom = float(sse_last.sum())
    return dict(
        windows=windows,
        model_accuracy_pct=100 * float(hits.sum()) / n,
        persistence_accuracy_pct=100 * float(hits_last.sum()) / n,
        skill_pct=None if denom == 0 else 100 * (1 - float(sse.sum()) / denom),
        zero_denominator=int(denom == 0),
        model_mse=float(sse.sum()) / n,
        persistence_mse=denom / n,
    )


def _leads(condition, sums, windows, **group):
    return [
        dict(
            condition=condition,
            **group,
            lead=i,
            nominal_ms=10 * i,
            **_scores(sums[:, i - 1], windows),
        )
        for i in range(1, H + 1)
    ]


def _timing(ms):
    lo, p01, p50, p99, hi = np.percentile(ms, [0, 1, 50, 99, 100])
    return dict(min_ms=lo, p01_ms=p01, median_ms=p50, p99_ms=p99, max_ms=hi)


def _trajectory(condition, trials, energy, active, forecasts, data, ts):
    """Nearest target quantiles, tied by manifest order. No forecasts in the ranking."""
    starts = np.concatenate(
        [np.arange(t["start"], t["start"] + t["n"] - 2 * H + 1) for t in trials]
    )
    r = np.concatenate(energy)
    channel = np.concatenate(active)
    curves = np.concatenate(forecasts)
    stops = np.cumsum([t["n"] - 2 * H + 1 for t in trials])
    for example, quantile in EXAMPLES.items():
        j = int(np.argmin(np.abs(r - np.quantile(r, quantile))))
        trial = trials[np.searchsorted(stops, j, side="right")]
        start = int(starts[j])
        c = int(channel[j])
        origin = start + H - 1
        for frame in range(1 - H, H + 1):
            yield dict(
                condition=condition,
                example=example,
                x=trial["x"],
                y=trial["y"],
                angle=trial["angle"],
                trial=trial["id"],
                taxel=c // 3 + 1,
                axis="XYZ"[c % 3],
                frame=frame,
                actual=float(data[origin + frame, c]),
                predicted=float(curves[j, frame - 1]) if frame > 0 else None,
                persistence=float(data[origin, c]) if frame > 0 else None,
                elapsed_ms=ts[origin + frame] - ts[origin],
                start_in_trial=start - trial["start"],
                window_change_rms=r[j],
            )


@torch.inference_mode()
def evaluate(net, data, rows, timestamps, out):
    """Use every eligible stride-one window once. Data and time are in SD and ms."""
    check(not getattr(net, "training", False), "set the frozen model to eval mode")
    ts = np.asarray(timestamps, dtype=np.float64)
    check(
        data.ndim == 2 and data.shape[1] == C and data.device.type == "cpu",
        "expected CPU [frames,72]",
    )
    check(ts.shape == (len(data),) and np.isfinite(ts).all(), "timestamp alignment")
    tables = {
        k: []
        for k in ("leads", "positions", "by_xy", "trials", "lead_times", "trajectories")
    }
    summary = {}
    for condition in CONDITIONS:
        trials = [r for r in rows if r["split"] == condition]
        check(len(trials) > 0, f"missing {condition}")
        count = 0
        total = np.zeros((4, H))
        by_xy = defaultdict(lambda: np.zeros_like(total))
        sizes = defaultdict(int)
        times, intervals, energy, active, forecasts = [], [], [], [], []
        for t in trials:
            start, n = t["start"], t["n"]
            check(
                0 <= start and start + n <= len(data) and n >= 2 * H,
                "invalid trial bounds",
            )
            dt = np.diff(ts[start : start + n])
            check((dt > 0).all(), "nonmonotone trial timestamps")
            intervals.append(dt)
            windows = n - 2 * H + 1
            ids = torch.arange(start, start + windows)
            origins = ids.numpy()[:, None] + H - 1
            times.append(ts[origins + LEADS] - ts[origins])
            sums = np.zeros_like(total)
            for indices in ids.split(256):
                x, y = batch(data, indices, H, H)
                # Choose the most active channel from targets only. Retain that
                # one channel per candidate so no second model pass is needed.
                last = (y - x[:, -1:]).abs()
                power = last.double().square()
                channel = power.sum(1).argmax(-1)
                energy.append(power.mean((1, 2)).sqrt().numpy())
                active.append(channel.numpy())
                pred = net(x)
                check(
                    pred.shape == y.shape and torch.isfinite(pred).all(),
                    "invalid prediction",
                )
                forecasts.append(pred[torch.arange(len(indices)), :, channel].numpy())
                error = (pred - y).abs()
                sums += torch.stack(
                    [
                        (error <= TOLERANCE).sum((0, 2)),
                        (last <= TOLERANCE).sum((0, 2)),
                        error.double().square().sum((0, 2)),
                        power.sum((0, 2)),
                    ]
                ).numpy()
            check(np.isfinite(sums).all(), "nonfinite error")
            xy = t["x"], t["y"]
            by_xy[xy] += sums
            sizes[xy] += windows
            total += sums
            count += windows
            tables["trials"].append(
                dict(
                    condition=condition,
                    x=xy[0],
                    y=xy[1],
                    angle=t["angle"],
                    trial=t["id"],
                    **_scores(sums, windows),
                )
            )
        for (x, y), sums in sorted(by_xy.items()):
            tables["by_xy"].append(
                dict(condition=condition, x=x, y=y, **_scores(sums, sizes[x, y]))
            )
            tables["positions"].extend(_leads(condition, sums, sizes[x, y], x=x, y=y))
        tables["leads"].extend(_leads(condition, total, count))
        tables["trajectories"].extend(
            _trajectory(condition, trials, energy, active, forecasts, data, ts)
        )
        times = np.concatenate(times)
        dt = np.concatenate(intervals)
        check(times.shape == (count, H), "incomplete window coverage")
        for lead in range(1, H + 1):
            tables["lead_times"].append(
                dict(
                    condition=condition,
                    lead=lead,
                    nominal_ms=10 * lead,
                    windows=count,
                    **_timing(times[:, lead - 1]),
                )
            )
        summary[condition] = dict(
            trials=len(trials),
            positions=len(by_xy),
            **_scores(total, count),
            intervals=len(dt),
            intervals_over_20ms=int((dt > 20).sum()),
            dt=_timing(dt),
            lead30=_timing(times[:, -1]),
            zero_denominator_leads=LEADS[total[3] == 0].tolist(),
        )
    out.mkdir(parents=True, exist_ok=True)
    for name, values in tables.items():
        _table(out / (name + ".csv"), values)
    write(out / "summary.json", summary)
    return summary
