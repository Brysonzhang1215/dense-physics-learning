"""Compare models on the same windows. Use persisted predictions to check matched coverage."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from debug_compare import summary

ROOT = Path("debug_results")
NEW = ROOT / "attention"
OLD = ROOT / "shared_B"


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def curve(folder):
    return [json.loads(z) for z in (folder / "curve.jsonl").read_text().splitlines()]


def main():
    config = read(NEW, "config")
    reference = read(OLD, "config")
    for key in (
        "split_sha",
        "source_manifest",
        "train",
        "val",
        "i",
        "h",
        "seed",
        "batch",
        "lr",
    ):
        assert config[key] == reference[key]
    log = curve(NEW)
    choice = log[-1]["best_epoch"]
    assert choice == read(NEW, "refit/config")["epochs"]
    assert all(r["examples"] == 547655 and r["updates"] == 2140 for r in log[1:])
    stats = {}
    for name in ["val", "refit/A", "refit/B"]:
        d, prev = read(NEW, name), read(OLD, name)
        assert d["windows"] == prev["windows"]
        assert (
            d["trained"]["trial_errors"].keys()
            == prev["trained"]["trial_errors"].keys()
        )
        np.testing.assert_allclose(
            d["persistence"]["mse"], prev["persistence"]["mse"], rtol=1e-5
        )
        np.testing.assert_allclose(
            [
                d["persistence"]["trial_errors"][k]
                for k in sorted(d["persistence"]["trial_errors"])
            ],
            [
                prev["persistence"]["trial_errors"][k]
                for k in sorted(prev["persistence"]["trial_errors"])
            ],
            rtol=1e-4,
        )
        m = d["trained"]
        base = prev["trained"]
        wins = sum(v < base["trial_errors"][k] for k, v in m["trial_errors"].items())
        stats[name] = dict(
            windows=d["windows"],
            mse=m["mse"],
            ref_mse=base["mse"],
            mae=m["mae"],
            ref_mae=base["mae"],
            persistence=d["persistence"]["mse"],
            skill=m["skill"],
            vs_mlp=m["mse"] / base["mse"] - 1,
            wins_vs_mlp=wins,
            paired_vs_mlp=summary({"persistence": base, "trained": m}),
            mse_by_lead_vs_mlp=(
                np.array(m["normal_mse"]["lead"]) / np.array(base["normal_mse"]["lead"])
                - 1
            ).tolist(),
            **summary(d),
        )
    stats["training"] = dict(
        best=choice,
        epochs=len(log) - 1,
        seconds=log[-1]["elapsed_seconds"],
        average_training_epoch=np.mean([r["seconds"] for r in log[1:]]),
        peak_bytes=max(r["peak_bytes"] for r in log[1:]),
    )
    stats["ablations"] = {k: v["mse"] for k, v in read(NEW, "ablation").items()}
    (NEW / "comparison.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    plot(log, choice, stats)


def plot(log, choice, stats):
    ink = "#172f46"
    orange = "#b84814"
    blue = "#036b76"
    gray = "#526579"
    plt.rcParams.update(
        {
            "text.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "font.size": 11,
            "axes.edgecolor": "#ced8e2",
            "axes.titleweight": "bold",
            "axes.labelcolor": gray,
            "axes.titlecolor": ink,
            "xtick.color": gray,
            "ytick.color": gray,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.6), dpi=165)
    fig.subplots_adjust(left=0.062, right=0.973, bottom=0.20, top=0.73, wspace=0.20)
    fig.text(
        0.04,
        0.91,
        "Transformer forecasts   /   30 frames in, 10 frames out",
        size=19,
        weight="bold",
    )
    fig.text(
        0.04,
        0.835,
        "130 validation grasps      •      22,233 forecast windows      •      Lower error is better",
        color=gray,
    )
    for a in (ax, bx):
        a.grid(axis="y", color="#e4eaf0")
        a.set_axisbelow(True)
        a.tick_params(pad=6)
        a.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    ax.set_title("Loss by epoch · normalised MSE × 1,000", loc="left", pad=12)
    for key, label, color in [
        ("val", "Validation", orange),
        ("train", "Training", blue),
    ]:
        y = [r[key]["mse"] * 1000 for r in log]
        ax.plot(range(len(log)), y, "o-", lw=2.2, c=color, label=label, ms=4)
    ax.set(xlabel="Epoch", ylim=(0, 6.4))
    ax.legend(frameon=False, loc="upper right")
    v = 1000 * stats["val"]["mse"]
    ax.scatter(choice, v, color=orange, edgecolor="white", s=80, zorder=5)
    ax.annotate(
        f"Best at epoch {choice}\n{v:.3f}",
        xy=(choice, v),
        xytext=(max(2, min(choice + 0.1 * len(log), len(log) * 0.58)), 3.65),
        arrowprops=dict(arrowstyle="-", color=orange, shrinkB=6),
        color=orange,
        weight="bold",
    )
    bx.set_title("Transformer error relative to the MLP", loc="left", pad=12)
    delta = np.array(stats["val"]["mse_by_lead_vs_mlp"]) * 100
    bx.axhline(0, color=gray, lw=1)
    bx.bar(range(1, 11), delta, color=np.where(delta < 0, blue, orange), width=0.65)
    bx.set_xticks(range(1, 11))
    bx.set_xlabel("Frames ahead")
    bx.set_ylim(-4, 7)
    bx.yaxis.set_major_formatter(lambda z, _: f"{z:g}%")
    for j, e in enumerate(delta, 1):
        bx.text(
            j,
            e + (0.2 if e > 0 else -0.2),
            f"{e:+.1f}",
            ha="center",
            va="bottom" if e > 0 else "top",
            size=9,
            color=blue if e < 0 else orange,
        )
    bx.text(5.8, 5.5, "Above zero · MLP wins", fontsize=10, color=orange, ha="center")
    bx.text(
        8.2, -2.7, "Below zero · Transformer wins", fontsize=10, color=blue, ha="center"
    )
    fig.text(
        0.04,
        0.04,
        "Each loss is measured on the full split, without smoothing. Epoch 0 copies the last reading. Both models use seed 42.",
        color=gray,
        fontsize=10,
    )
    fig.savefig(NEW / "loss.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
