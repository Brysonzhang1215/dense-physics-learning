from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("results")
times = np.load("data/ms.npy")
rows = json.loads((root / "manifest.json").read_text())
rng = np.random.default_rng(42)
lines = [
    "# Detailed results",
    "",
    "All errors use native coverage unless marked common. Brackets give 95% percentile intervals for the mean of trial MSEs, resampling whole trials within the observed sample 2,000 times. They do not capture uncertainty across new positions or objects. Low and high refer to mean squared forecast change relative to the last input frame, split at the training median for each horizon. Low change is a proxy for static contact.",
    "",
    "| Run | Split | Model | MSE | MAE | Raw MSE | Raw MAE | Skill | Low MSE | High MSE | Trial mean [95%] |",
    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
    }
)
fig, grid = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
for num, k in enumerate("AB"):
    folder = root / k
    for s in ["val", "A", "B", "val_common", "A_common", "B_common"]:
        d = json.loads((folder / (s + ".json")).read_text())
        for model in ["persistence", "velocity", "ridge", "mlp", "gru"]:
            m = d[model]
            v = np.array(list(m["trial_errors"].values()))
            lo, hi = np.percentile(rng.choice(v, (2000, len(v))).mean(1), [2.5, 97.5])
            fields = [
                m["mse"],
                m["mae"],
                m["raw_mse"]["mean"],
                m["raw_mae"]["mean"],
                m.get("skill", 0),
                m["low_mse"],
                m["high_mse"],
            ]
            lines.append(
                f"| {k} | {s} | {model} | "
                + " | ".join(f"{x:.6g}" if x is not None else "—" for x in fields)
                + f" | {v.mean():.5g} [{lo:.5g}, {hi:.5g}] |"
            )
    log = [json.loads(x) for x in (folder / "gru_inner.jsonl").read_text().splitlines()]
    ax = grid[num, 0]
    for label, c in [("train", "#157e80"), ("val", "#be5526")]:
        ax.semilogy(
            range(1, len(log) + 1), [r[label]["mse"] for r in log], color=c, label=label
        )
    ax.axhline(
        json.loads((folder / "val.json").read_text())["persistence"]["mse"],
        ls=":",
        color="#495469",
        label="val persistence",
    )
    ax.set(title=f"{k}   Normalised MSE", xlabel="Epoch")
    ax.legend(frameon=False, fontsize=8)
    z = np.load(folder / "val.npz")
    ax = grid[num, 1]
    ids = z["start"] + z["target"].shape[1] - 1
    channel = 2
    for name, c in [("target", "#243148"), ("gru", "#be5526"), ("ridge", "#157e80")]:
        ax.plot(times[ids], z[name][:, -1, channel], label=name, color=c, lw=1.3)
    ax.set(
        title=f"{k}   First validation trial · taxel 0, Z",
        xlabel="Recorded time (ms)",
        ylabel="Raw reading",
    )
    ax.legend(frameon=False, fontsize=8)
    ax = grid[num, 2]
    e = abs(z["target"] - z["gru"]).mean((0, 1)).reshape(24, 3).mean(1).reshape(6, 4)
    im = ax.imshow(e, cmap="viridis", aspect="auto")
    for j in range(24):
        ax.text(
            j % 4,
            j // 4,
            str(j),
            color="white" if e.flat[j] < np.median(e) else "black",
            ha="center",
            va="center",
        )
    ax.set(
        title=f"{k}   GRU raw MAE by taxel",
        xticks=[],
        yticks=[],
        xlabel="Index order · physical orientation unverified",
    )
    fig.colorbar(im, ax=ax, shrink=0.8)
fig.savefig(root / "diagnostics.png", dpi=155)
(root / "metrics.md").write_text("\n".join(lines) + "\n")
