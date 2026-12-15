"""Inner validation for the 30→30 and 30→50 experiments. All errors use training-standardised units."""

from collections import defaultdict

import numpy as np
import torch

from run import batch, check

TOLERANCES = (0.005, 0.01, 0.02, 0.05, 0.1)
BOOTSTRAPS = 4000


def _position(row):
    label = row["object"]
    if label.startswith("woodBar"):
        label = "wood"
    return f"{label}/{row['x']}/{row['y']}"


def _validate_indices(rows, train_idx, val_idx, length, horizon=30):
    """Require the actual complete set of within-trial starts in manifest order."""
    check(horizon in (30, 50), "expected 30 or 50 future frames")
    span = 30 + horizon
    positions = {}
    end = 0
    validation = []
    for role, idx in [("train", train_idx), ("val", val_idx)]:
        selected = [r for r in rows if r["split"] == role]
        check(selected, f"empty {role} split")
        for row in selected:
            check(
                positions.setdefault(_position(row), role) == role, "position leakage"
            )
        expected = np.concatenate(
            [np.arange(r["start"], r["start"] + r["n"] - span + 1) for r in selected]
        )
        check(
            len(idx) and np.array_equal(idx.cpu().numpy(), expected), f"{role} windows"
        )
        if role == "val":
            validation = selected
    ids = set()
    for r in rows:
        if r["split"] not in ("train", "val"):
            continue
        check(
            r["n"] >= span and r["start"] >= end,
            "short, overlapping or unordered trials",
        )
        end = r["start"] + r["n"]
        check(end <= length and r["id"] not in ids, "trial bounds or duplicate ID")
        ids.add(r["id"])
    return validation


def _features(x, y):
    """Only for stratification. The model never receives these statistics."""
    future = (y - x[:, -1:]).square().mean((1, 2), dtype=torch.float64)
    jumps = torch.diff(y, dim=1, prepend=x[:, -1:]).square().mean(2).amax(1).sqrt()
    offset = x[:, -1].square().mean(1).sqrt()
    history = x.diff(dim=1).square().mean((1, 2)).sqrt()
    noise = (x[:, -1] - x[:, -2]).square().mean(1).sqrt()
    return torch.stack((future, jumps, offset, history, noise), 1)


@torch.inference_mode()
def train_thresholds(data, train_idx, horizon=30):
    """Training-only median and 90th-percentile cutoffs, streamed in bounded batches."""
    check(horizon in (30, 50), "expected 30 or 50 future frames")
    features = torch.cat(
        [_features(*batch(data, b, 30, horizon)) for b in train_idx.split(1024)]
    )
    values = features.cpu().numpy()
    check(np.isfinite(values).all(), "nonfinite training window")
    return dict(
        dynamics_median_mse=float(np.median(values[:, 0])),
        jump_p90_rms=float(np.quantile(values[:, 1], 0.90)),
        offset_p90_rms=float(np.quantile(values[:, 2], 0.90)),
        history_median_rms=float(np.median(values[:, 3])),
        direction_min=max(float(np.median(values[:, 4])), 1e-8),
    )


def _ratio(error, baseline):
    return float(1 - error / baseline) if baseline > 0 else None


def _summary(n, scores):
    mse, mae, baseline = (float(v) for v in scores)
    return dict(
        windows=int(n),
        mse=mse,
        mae=mae,
        persistence_mse=baseline,
        skill=_ratio(mse, baseline),
    )


def paired_interval(candidate, reference=None):
    """Window-weighted MSE reduction, resampling entire positions in matched pairs.

    Reference defaults to the same windows' persistence errors. The interval is
    descriptive. Validation positions are few and used to select checkpoints.
    """
    key = "mse" if reference is not None else "persistence_mse"
    if reference is None:
        reference = candidate
    a, b = candidate["positions"], reference["positions"]
    check(a.keys() == b.keys(), "position mismatch")
    ids = sorted(a)
    check(all(a[k]["windows"] == b[k]["windows"] for k in ids), "window mismatch")
    windows = np.array([a[k]["windows"] for k in ids])
    err = np.array([a[k]["mse"] for k in ids])
    ref = np.array([b[k][key] for k in ids])
    draws = np.random.default_rng(42).integers(len(ids), size=(BOOTSTRAPS, len(ids)))
    den = (windows * ref)[draws].sum(1)
    num = (windows * err)[draws].sum(1)
    valid = den > 0
    interval = None
    if valid.any() and len(ids) > 1:
        interval = np.percentile(1 - num[valid] / den[valid], [2.5, 97.5]).tolist()
    ca, cb = candidate["trials"], reference["trials"]
    check(ca.keys() == cb.keys(), "trial mismatch")
    return dict(
        skill=_ratio(err @ windows, ref @ windows),
        positions=len(ids),
        position_wins=int((err < ref).sum()),
        trials=len(ca),
        trial_wins=sum(ca[t]["mse"] < cb[t][key] for t in ca),
        bootstrap_position_95=interval,
        valid_draws=int(valid.sum()),
    )


def _groups(validation, table, horizon):
    trials, positions = {}, defaultdict(list)
    start = 0
    for r in validation:
        n = r["n"] - (30 + horizon) + 1
        stats = table[start : start + n]
        trials[r["id"]] = _summary(n, stats.mean(0))
        positions[_position(r)].append(stats)
        start += n
    check(start == len(table), "trial coverage")
    grouped = {}
    for name, parts in sorted(positions.items()):
        block = np.concatenate(parts)
        grouped[name] = dict(_summary(len(block), block.mean(0)), trials=len(parts))
    return trials, grouped


def _subsets(table, features, thresholds):
    _, jump, offset, history, _ = features.T
    low = table[:, 2] <= thresholds["dynamics_median_mse"]
    abrupt = jump > thresholds["jump_p90_rms"]
    high = offset > thresholds["offset_p90_rms"]
    quiet = history <= thresholds["history_median_rms"]
    groups = dict(
        low=low,
        high=~low,
        abrupt=abrupt,
        gradual=~abrupt,
        high_offset=high,
        ordinary_offset=~high,
        quiet_history=quiet,
        quiet_high_offset=quiet & high,
        quiet_ordinary_offset=quiet & ~high,
        abrupt_from_quiet=quiet & abrupt,
    )
    total = table[:, 0].sum()
    results = {}
    for name, mask in groups.items():
        selected = table[mask]
        if len(selected):
            stats = _summary(len(selected), selected.mean(0))
            stats["sse_share"] = float(selected[:, 0].sum() / total) if total else None
        else:
            stats = dict(
                windows=0,
                mse=None,
                mae=None,
                persistence_mse=None,
                skill=None,
                sse_share=None,
            )
        results[name] = stats
    return results


@torch.inference_mode()
def score_epoch(predict, data, train_idx, val_idx, thresholds=None, horizon=30):
    """Scalar inner-validation scores. Only reuse train_thresholds for the same horizon."""
    if thresholds is None:
        thresholds = train_thresholds(data, train_idx, horizon)
    return _evaluate(predict, data, val_idx, thresholds, horizon=horizon)


@torch.inference_mode()
def score(model, data, rows, train_idx, val_idx, horizon=30):
    """Evaluate all validation windows for the requested horizon. Pass an eval-mode callable."""
    check(data.ndim == 2 and data.shape[1] == 72, "expected taxel-major XYZ")
    validation = _validate_indices(rows, train_idx, val_idx, len(data), horizon)
    return _evaluate(
        model,
        data,
        val_idx,
        train_thresholds(data, train_idx, horizon),
        validation,
        horizon,
    )


def _evaluate(model, data, val_idx, thresholds, validation=None, horizon=30):
    """Tolerance is scalar absolute error <= cutoff over all forecast elements.

    Change R² pools scalar targets y - x_last and centres on their pooled mean.
    Direction compares signs for absolute target changes strictly larger than
    the training median RMS final observed step (floor 1e-8). A zero prediction
    is incorrect on that subset. Undefined scores are JSON nulls.
    """
    check(not getattr(model, "training", False), "model must be in eval mode")
    check(horizon in (30, 50), "expected 30 or 50 future frames")
    device = data.device
    sums = torch.zeros(3, horizon, 72, device=device, dtype=torch.float64)
    counts = torch.zeros(len(TOLERANCES) + 2, device=device, dtype=torch.int64)
    moments = sums.new_zeros(2)
    features, window_errors = [], []
    for b in val_idx.split(256):
        x, y = batch(data, b, 30, horizon)
        p = model(x)
        check(p.shape == y.shape and torch.isfinite(p).all(), "invalid forecast")
        change = y - x[:, -1:]
        error = (p - y).abs()
        stats = torch.stack((error.square(), error, change.square()))
        sums += stats.sum(1, dtype=torch.float64)
        window_errors.append(stats.mean((2, 3), dtype=torch.float64).T)
        if validation is not None:
            features.append(_features(x, y))
        for i, cut in enumerate(TOLERANCES):
            counts[i] += (error <= cut).sum()
        large = change.abs() > thresholds["direction_min"]
        direction = (p - x[:, -1:]).sign() == change.sign()
        counts[-2] += large.sum()
        counts[-1] += (large & direction).sum()
        target = change.double()
        moments[0] += target.sum()
        moments[1] += target.square().sum()
    n = len(val_idx)
    size = n * horizon * 72
    values = sums.cpu().numpy() / n
    check(np.isfinite(values).all(), "invalid validation metrics")
    counts = counts.tolist()
    table = torch.cat(window_errors).cpu().numpy()
    scores = _summary(n, values.mean((1, 2)))
    # Centre changes in float64. Use the same high precision for the raw
    # second moment to avoid inflating R² on near-constant target changes.
    mean, second = (moments / size).tolist()
    variance = second - mean**2
    if variance <= 1e-12 * second:
        variance = 0.0
    scores["change_r2"] = _ratio(scores["mse"], variance)
    scores["thresholds"] = thresholds
    scores["tolerance"] = {str(t): count / size for t, count in zip(TOLERANCES, counts)}
    scores["direction_count"] = counts[-2]
    scores["direction_accuracy"] = counts[-1] / counts[-2] if counts[-2] else None
    lead, absolute, base = values.mean(2)
    scores["lead_mse"] = lead.tolist()
    scores["lead_mae"] = absolute.tolist()
    scores["lead_skill"] = [_ratio(m, p) for m, p in zip(lead, base)]
    scores["bands"] = {
        f"{i + 1}-{i + 10}": _summary(n, values[:, i : i + 10].mean((1, 2)))
        for i in range(0, horizon, 10)
    }
    if horizon == 50:
        # Both ranges use precisely the same eligible 80-frame windows.
        scores["lead_ranges"] = {
            "1-30": _summary(n, values[:, :30].mean((1, 2))),
            "31-50": _summary(n, values[:, 30:].mean((1, 2))),
        }
    if validation is None:
        low = table[:, 2] <= thresholds["dynamics_median_mse"]
        for name, mask in (("low_mse", low), ("high_mse", ~low)):
            scores[name] = float(table[mask, 0].mean()) if mask.any() else None
        return scores
    features = torch.cat(features).cpu().numpy()
    check(np.isfinite(features).all(), "invalid validation window")
    channel = values.mean(1).reshape(3, 24, 3)
    scores["channel_mse"] = channel[0].flatten().tolist()
    scores["axis"] = {k: _summary(n, v) for k, v in zip("XYZ", channel.mean(1).T)}
    scores["taxel"] = {
        str(i + 1): _summary(n, v) for i, v in enumerate(channel.mean(2).T)
    }
    scores["trials"], scores["positions"] = _groups(validation, table, horizon)
    scores["subsets"] = _subsets(table, features, thresholds)
    scores["low_mse"] = scores["subsets"]["low"]["mse"]
    scores["high_mse"] = scores["subsets"]["high"]["mse"]
    scores["uncertainty"] = paired_interval(scores)
    return scores
