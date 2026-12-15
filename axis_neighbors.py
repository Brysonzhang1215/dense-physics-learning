"""Exact history matching on the development split. Run on CPU after the audit.

All pair choices use observed samples only. The future fields and the two
illustrations are retrospective diagnostics, never inputs or selection scores.
"""

import argparse
from pathlib import Path
import json

import numpy as np
import torch

import run
from debug_train import MANIFEST


def output_dir(horizon):
    run.check(horizon in (30, 50), "expected 30 or 50 future frames")
    return Path("axis50_results" if horizon == 50 else "axis_results") / "neighbors"


KINDS = ("absolute", "anchored")


def pair_mse(sequences):
    flat = np.ascontiguousarray(sequences, dtype=np.float64).reshape(len(sequences), -1)
    gram = flat @ flat.T
    norm = gram.diagonal().copy()
    gram *= -2
    gram += norm[None, :]
    gram += norm[:, None]
    return np.maximum(gram, 0, out=gram) / flat.shape[1]


def nearest(x, xy, train):
    """Exact nearest training row at a different XY, per query and history metric."""
    allowed = (xy[:, None] != xy[None, :]) & train[None, :]
    good = allowed.any(axis=1)
    records = {}
    for kind, observations in zip(KINDS, (x, x - x[:, -1:])):
        d = pair_mse(observations)
        d[~allowed] = np.inf
        other = d.argmin(axis=1)
        records[kind] = (other, np.sqrt(d[np.arange(len(x)), other]))
    return allowed, good, records


def matches(rows, data, horizon=30):
    """Same object and within-trial sample offset, with the angles left free."""
    train = np.array([r["split"] == "train" for r in rows])
    xy = np.unique([(r["x"], r["y"]) for r in rows], axis=0, return_inverse=True)[
        1
    ].ravel()
    starts = np.array([r["start"] for r in rows])
    run.check(horizon in (30, 50), "expected 30 or 50 future frames")
    lengths = np.array([r["n"] - (30 + horizon) + 1 for r in rows])
    run.check(np.all(lengths > 0), "short trial")
    columns = {}
    for t in range(max(lengths)):
        active = np.flatnonzero(lengths > t)
        past = starts[active] + t
        x = data[past[:, None] + np.arange(30)]
        allowed, good, records = nearest(x, xy[active], train[active])
        run.check(np.all(good | train[active]), "unmatched validation history")
        query = np.flatnonzero(good)
        if not len(query):
            continue
        # Retrieve future targets only after both neighbor assignments are fixed.
        actual = data[past[:, None] + np.arange(30, 30 + horizon)] - x[:, -1:]
        divergence = pair_mse(actual)
        count = allowed.sum(1)[query]
        fields = dict(
            row=active[query],
            train=train[active[query]],
            t=np.full(len(query), t),
            candidates=count,
            persistence=np.square(actual[query]).mean(axis=(1, 2)),
            unmatched=(divergence * allowed).sum(1)[query] / count,
        )
        for kind, (other, distance) in records.items():
            fields[kind + "_match"] = active[other[query]]
            fields[kind + "_past"] = distance[query]
            fields[kind + "_future"] = np.sqrt(divergence[query, other[query]])
        for name, values in fields.items():
            columns.setdefault(name, []).append(values)
    return {name: np.concatenate(arrays) for name, arrays in columns.items()}


def summarize(d, mask):
    out = dict(
        windows=int(mask.sum()),
        distinct_grasps=int(np.unique(d["row"][mask]).size),
        candidates_min=int(d["candidates"][mask].min()),
        candidates_median=float(np.median(d["candidates"][mask])),
        persistence_mse=float(d["persistence"][mask].mean()),
        mean_unmatched_mse=float(d["unmatched"][mask].mean()),
    )
    for kind in KINDS:
        past = d[kind + "_past"][mask]
        future = d[kind + "_future"][mask]
        close = d[kind + "_close"][mask]
        divergent = d[kind + "_divergent"][mask]
        out[kind] = dict(
            median_past_rmse=float(np.median(past)),
            median_future_rmse=float(np.median(future)),
            future_change_mse=float(np.square(future).mean()),
            close_windows=int(close.sum()),
            divergent_close_windows=int(divergent.sum()),
            grasps_with_divergent_close_match=int(
                np.unique(d["row"][mask][divergent]).size
            ),
            close_future_rmse_quantiles=(
                np.quantile(future[close], [0.5, 0.9, 0.99]).tolist()
                if close.any()
                else None
            ),
        )
    return out


def example(rows, data, table, idx, horizon=30):
    i, j = table["row"][idx], table["anchored_match"][idx]
    t = table["t"][idx]
    a, b = rows[i], rows[j]
    run.check(
        a["split"] == "val"
        and b["split"] == "train"
        and (a["x"], a["y"]) != (b["x"], b["y"])
        and a["object"] == b["object"],
        "example split",
    )
    signals = data[
        np.array([a["start"], b["start"]])[:, None] + t + np.arange(30 + horizon)
    ]
    offset = np.sqrt(np.square(signals[0, 29] - signals[1, 29]).mean())
    signals = signals - signals[:, 29:30]
    differences = np.diff(signals, axis=0)[0]
    # Restrict to channels no further apart during the input than the
    # pair-wide history RMSE. Show the largest future discrepancy in this subset.
    past = np.square(differences[:30]).mean(0)
    future = np.square(differences[30:]).mean(0)
    channel = np.where(past <= past.mean(), future, -1).argmax()
    # Recompute both original distances directly for an independent alignment check.
    observed = (signals[0, :30] - signals[1, :30]).astype(np.float64)
    for field, samples in [("past", observed), ("future", differences[30:])]:
        np.testing.assert_allclose(
            np.sqrt(np.square(samples).mean()),
            table["anchored_" + field][idx],
            rtol=2e-5,
            atol=1e-8,
        )
    info = dict(
        validation_id=a["id"],
        train_id=b["id"],
        offset=int(t),
        last_observation_rmse=float(offset),
        zero_based_channel=int(channel),
        channel_past_rmse=float(np.sqrt(past[channel])),
        channel_future_rmse=float(np.sqrt(future[channel])),
        past_rmse=float(table["anchored_past"][idx]),
        future_change_rmse=float(table["anchored_future"][idx]),
    )
    return info, signals[:, :, channel]


def draw(examples, horizon=30):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9), dpi=165)
    fig.subplots_adjust(left=0.093, right=0.98, bottom=0.255, top=0.67, wspace=0.27)
    dark, muted, teal, rust = "#142f49", "#50667b", "#08747b", "#b74b14"
    fig.text(
        0.035,
        0.92,
        "Close tactile histories at different positions",
        weight="bold",
        size=18,
        color=dark,
    )
    fig.text(
        0.035,
        0.844,
        "Each trace is relative to its last input. RMSE uses all 72 channels.",
        size=11,
        color=muted,
    )
    for ax, title, (info, signals) in zip(
        axes, ("Median future gap", "Largest relative growth"), examples
    ):
        axis = info["zero_based_channel"]
        ax.axvspan(0.5, horizon, color="#edf3fa")
        ax.axvline(0.5, color=muted, ls=":", lw=1.2)
        for seq, label, color, style in zip(
            signals, ["Validation", "Training match"], [teal, rust], ["-", "--"]
        ):
            ax.plot(
                np.arange(-29, 1 + horizon),
                seq,
                color=color,
                ls=style,
                lw=2.1,
                label=label,
            )
        ax.set_title(
            f"{title}   /   Taxel {axis // 3 + 1}, {'XYZ'[axis % 3]}",
            color=dark,
            loc="left",
            weight="bold",
            fontsize=12.5,
            pad=11,
        )
        ax.tick_params(colors=muted, length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_xlim(-29, horizon)
        ax.set_xticks([-29, *range(-20, horizon + 1, 10)])
        ax.grid(axis="y", color="#dfe7ef")
        ax.set_axisbelow(True)
        ax.set_xlabel("Frame relative to the last input", color=muted)
        ax.text(
            0,
            -0.35,
            f"History RMSE {info['past_rmse']:.4f}   ·   Future change RMSE {info['future_change_rmse']:.4f}",
            transform=ax.transAxes,
            color=dark,
            fontsize=10,
            weight="bold",
        )
    axes[0].set_ylabel("Standardised change", color=muted)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.904),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.035,
        0.026,
        "Shading marks the future. Each panel shows a channel chosen for a large future gap after matching. The scales differ.",
        color=muted,
        size=10,
    )
    fig.savefig(output_dir(horizon) / "examples.png")
    plt.close(fig)


@torch.inference_mode()
def baseline_errors(path, rows, data, mu, sd, table, horizon=30):
    """Retrospective error concentrations for the untouched independent baseline."""
    from tactile_transformer import TactileTransformer

    from axis_weights import load_selection

    saved = (
        load_selection(path)
        if path.suffix == ".npz"
        else torch.load(path, map_location="cpu", weights_only=True)
    )
    cfg = saved["config"]
    if horizon == 30:
        epoch, expected = 23, 0.02001874763
    else:
        run.check(horizon == 50, "expected 30 or 50 future frames")
        folder = Path("reference50")
        if not folder.is_dir():
            folder = Path("debug_results/long50/w24")
        run.check(
            json.loads((folder / "config.json").read_text()) == cfg, "reference config"
        )
        history = [
            json.loads(line)
            for line in (folder / "curve.jsonl").read_text().splitlines()
        ]
        best = min(history, key=lambda r: r["val"]["mse"])
        epoch, expected = best["epoch"], best["val"]["mse"]
        run.check(history[-1]["best_epoch"] == epoch, "reference selection")
    run.check(
        (cfg["kind"], cfg["width"], cfg["i"], cfg["h"], cfg["seed"], saved["epoch"])
        == ("transformer", 24, 30, horizon, 42, epoch)
        and cfg["source_manifest"] == MANIFEST
        and not cfg["alt"],
        "expected original baseline checkpoint",
    )
    torch.testing.assert_close(mu, saved["mean"])
    torch.testing.assert_close(sd, saved["sd"])
    model = TactileTransformer(horizon=horizon).eval()
    model.load_state_dict(saved["model"])
    starts = np.array([r["start"] for r in rows])[table["row"]] + table["t"]
    np.testing.assert_array_equal(
        np.sort(starts), run.starts(rows, ["val"], 30, horizon).numpy()
    )
    errors = []
    for i in torch.from_numpy(starts).split(256):
        x, y = run.batch(torch.from_numpy(data), i, 30, horizon)
        errors.append((model(x) - y).square().mean(dim=(1, 2)).numpy())
    mse = np.concatenate(errors).astype(np.float64)
    np.testing.assert_allclose(mse.mean(), expected, rtol=1e-4)
    out = dict(validation_mse=mse.mean())
    for kind in KINDS:
        close = table[kind + "_close"]
        divergent = table[kind + "_divergent"]
        out[kind] = {}
        for name, mask in [
            ("divergent_close", divergent),
            ("other_close", close & ~divergent),
            ("far", ~close),
        ]:
            if mask.any():
                out[kind][name] = dict(
                    windows=int(mask.sum()),
                    mse=mse[mask].mean(),
                    persistence_mse=float(table["persistence"][mask].mean()),
                    share_of_total_squared_error=mse[mask].sum() / mse.sum(),
                )
    return out


def main(checkpoint=None, horizon=30):
    out = output_dir(horizon)
    run.D = "cpu"
    torch.set_num_threads(3)
    raw, rows, sha = run.load()
    run.check(sha == MANIFEST, "unexpected manifest")
    rows = [r for r in rows if r["split"] in ("train", "val")]
    frame_ids = run.starts(rows, ["train"], 1, 0)
    sd, mu = torch.std_mean(raw[frame_ids].double(), dim=0, unbiased=False)
    sd = torch.where(sd < 1e-6, 1.0, sd)
    data = torch.zeros_like(raw)
    ids = run.starts(rows, ["train", "val"], 1, 0)
    data[ids] = (raw[ids] - mu.float()) / sd.float()
    data = data.numpy()
    out.mkdir(exist_ok=True, parents=True)
    results = dict(
        manifest_sha256=sha,
        procedure=[
            f"For every 30-to-{horizon} validation window, match a training window on the same object and zero-based sample offset, at a different XY position. All angles are allowed.",
            "Use the exact minimum history RMSE over the full 30 by 72 training-standardised observations. Absolute compares levels. Anchored first subtracts each history's last reading per channel.",
            f"Future change RMSE compares the {horizon} by 72 futures relative to their own last observed readings. Unmatched MSE averages over every eligible candidate at the same object and offset.",
            "Close means history RMSE at or below the same object's training median nearest-neighbor distance. Divergent means a close pair whose future change RMSE exceeds the 95th percentile among close training pairs. Calibration uses other-position training matches only.",
            "Illustrations show the median future RMSE among close anchored matches and the greatest future-to-history RMSE ratio among divergent close anchored matches. Among channels with past RMSE at most the pair-wide past RMSE, show the largest future gap. Overlapping windows are dependent. Neighbor errors do not estimate irreducible uncertainty.",
        ],
        objects={},
        groups={},
    )
    validation = {}
    calibration_count = 0
    for obj in sorted({r["object"] for r in rows}):
        indices = np.array([i for i, r in enumerate(rows) if r["object"] == obj])
        table = matches([rows[i] for i in indices], data, horizon)
        train = table["train"]
        calibration_count += int(train.sum())
        table["row"] = indices[table["row"]]
        thresholds = {}
        for kind in KINDS:
            table[kind + "_match"] = indices[table[kind + "_match"]]
            history = table[kind + "_past"]
            change = table[kind + "_future"]
            limit = np.median(history[train])
            close = history <= limit
            tail = np.quantile(change[train & close], 0.95)
            table[kind + "_close"] = close
            table[kind + "_divergent"] = close & (change > tail)
            thresholds[kind] = dict(
                past_median=float(limit), close_future_p95=float(tail)
            )
        results["objects"][obj] = dict(
            thresholds=thresholds,
            train_pairs=int(train.sum()),
            **summarize(table, ~train),
        )
        for name, values in table.items():
            validation.setdefault(name, []).append(values[~train])
        print(obj, int(train.sum()), int((~train).sum()), flush=True)
    v = {k: np.concatenate(arrays) for k, arrays in validation.items()}
    val_count = sum(r["n"] - (30 + horizon) + 1 for r in rows if r["split"] == "val")
    total = sum(r["n"] - (30 + horizon) + 1 for r in rows if r["split"] == "train")
    expected = {30: (483455, 19633), 50: (419255, 17033)}[horizon]
    run.check(
        (total, val_count) == expected and val_count == len(v["row"]), "window counts"
    )
    results["train_windows_without_other_position_at_same_offset"] = (
        total - calibration_count
    )
    results["overall"] = summarize(v, np.ones(val_count, bool))
    groups = np.array(
        [
            ("wood" if r["object"].startswith("woodBar") else r["object"])
            + f"_{r['x']}_{r['y']}"
            for r in rows
        ]
    )
    for group in np.unique(groups[v["row"]]):
        results["groups"][group] = summarize(v, groups[v["row"]] == group)
    close = np.flatnonzero(v["anchored_close"])
    order = close[np.argsort(v["anchored_future"][close])]
    divergent = np.flatnonzero(v["anchored_divergent"])
    ratios = v["anchored_future"][divergent] / np.maximum(
        v["anchored_past"][divergent], 1e-12
    )
    selected = divergent[ratios.argmax()]
    examples = [
        example(rows, data, v, i, horizon) for i in (order[len(order) // 2], selected)
    ]
    results["examples"] = [info for info, _ in examples]
    if checkpoint:
        results["baseline_errors"] = baseline_errors(
            checkpoint, rows, data, mu, sd, v, horizon
        )
    run.write(out / "summary.json", results)
    draw(examples, horizon)
    print(json.dumps(results["overall"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Original seed-42 best.pt or reference.npz for this horizon",
    )
    parser.add_argument("--horizon", type=int, choices=(30, 50), default=30)
    args = parser.parse_args()
    main(args.baseline, args.horizon)
