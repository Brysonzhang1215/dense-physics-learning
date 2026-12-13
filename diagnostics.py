"""Training-only signal diagnostics by phase, sampled at nominal 100 Hz."""

import json
import numpy as np
from pathlib import Path


def main():
    rows = json.loads(Path("results/manifest.json").read_text())
    a = np.load("data/raw.npy", mmap_mode="r")
    t = np.load("data/ms.npy")
    out = {}
    for phase in ["early", "late"]:
        trials = []
        for r in rows:
            if r["split"] != "train":
                continue
            s = slice(r["start"], r["start"] + r["n"])
            x = (
                a[s][(t[s] < 200) if phase == "early" else (t[s] >= 200)]
                .astype(float)
                .reshape(-1, 24, 3)
            )
            d = np.diff(x, axis=0)
            z = x - x.mean(0)
            spectrum = (abs(np.fft.rfft(z, n=256, axis=0)) ** 2).mean(1) / (
                len(x) * 100
            )
            spectrum[1:-1] *= 2
            trials.append(
                dict(
                    lag1=(z[1:] * z[:-1]).sum((0, 1))
                    / np.maximum(1, (z * z).sum((0, 1))),
                    mean_abs_change=abs(d).mean((0, 1)),
                    persistence_mse=(d * d).mean((0, 1)),
                    psd=spectrum,
                )
            )
        out[phase] = {
            k: np.mean([v[k] for v in trials], axis=0).tolist() for k in trials[0]
        }
    Path("results/signal.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
