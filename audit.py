import hashlib, io, json, zipfile
from pathlib import Path
from collections import Counter
import numpy as np
import h5py


def flatten(a):
    assert a.ndim == 3 and a.shape[1:] == (24, 3)
    return a.reshape(len(a), 72)


def windows(n):
    return max(0, n - 59)


def group(row):
    return (
        "wood" if row["object"].startswith("woodBar") else row["object"],
        row["x"],
        row["y"],
    )


def assign(rows):
    groups = Counter(group(r) for r in rows)
    roles = {}
    for obj in sorted(set(k[0] for k in groups)):
        keys = sorted(k for k in groups if k[0] == obj)
        if obj == "metalBar":
            roles.update(dict.fromkeys(keys, "B"))
            continue
        singles = [k for k in keys if groups[k] == (35 if obj == "wood" else 10)]
        edge = singles[-1]
        near = sorted(
            singles, key=lambda k: sum((i - j) ** 2 for i, j in zip(k[1:], edge[1:]))
        )
        test = near[: 2 if obj == "pringlesCan" else 1]
        valid = singles[: max(1, round(len(keys) * 0.05))]
        assert not set(test) & set(valid)
        for k in keys:
            roles[k] = "A" if k in test else "val" if k in valid else "train"
    for r in rows:
        r["split"] = roles[group(r)]


def audit():
    src = Path("data/raw.zip")
    assert (
        hashlib.md5(src.read_bytes()).hexdigest() == "24e0ce15791f0b9ab10a41946797a084"
    )
    rows = []
    signals = []
    times = []
    seen = {}
    dups = []
    counts = Counter()
    offset = 0
    with zipfile.ZipFile(src) as z:
        for name in sorted(z.namelist()):
            with h5py.File(io.BytesIO(z.read(name))) as f:
                for obj, poses in f.items():
                    for pose, labs in poses.items():
                        x, y, angle = map(int, pose.split("_")[1:])
                        for label, reps in labs.items():
                            for rep, g in reps.items():
                                assert set(g) == {"sensor1", "sensor2"}
                                counts[obj] += 1
                                a = flatten(g["sensor1/tactile_data_raw"][:])
                                t = g["sensor1/tactile_timestamps"][:].reshape(-1)
                                assert (
                                    len(t) == len(a)
                                    and np.isfinite(a).all()
                                    and np.isfinite(t).all()
                                )
                                h = hashlib.sha256(a.tobytes()).hexdigest()
                                if h in seen:
                                    dups.append([g.name, seen[h]])
                                    continue
                                seen[h] = g.name
                                rows.append(
                                    dict(
                                        id=g.name,
                                        object=obj,
                                        x=x,
                                        y=y,
                                        angle=angle,
                                        label=label,
                                        start=offset,
                                        n=len(a),
                                        windows=windows(len(a)),
                                        nonpositive=int((np.diff(t) <= 0).sum()),
                                    )
                                )
                                signals.append(a.astype("f"))
                                times.append(t)
                                offset += len(a)
    assign(rows)
    dt = np.concatenate([np.diff(t) for t in times])
    stats = dict(
        raw=dict(counts),
        duplicates=dups,
        unique=len(rows),
        poses=len(set(r["id"].split("/")[2] + r["object"] for r in rows)),
        frames=offset,
        lengths=Counter(map(len, times)),
        dt_ms=np.percentile(dt, [0, 1, 50, 99, 100]).tolist(),
        nonpositive=int((dt <= 0).sum()),
        over20ms=int((dt > 20).sum()),
        labels=Counter(r["label"] for r in rows),
        splits={},
    )
    for split in ["train", "val", "A", "B"]:
        sub = [r for r in rows if r["split"] == split]
        stats["splits"][split] = dict(
            trials=len(sub),
            frames=sum(r["n"] for r in sub),
            windows=sum(r["windows"] for r in sub),
            objects=Counter(r["object"] for r in sub),
        )
    Path("results").mkdir(exist_ok=True)
    dest = Path("results/manifest.json")
    content = json.dumps(rows, sort_keys=True, indent=1)
    if dest.exists() and dest.read_text() != content:
        raise ValueError("Frozen manifest changed")
    dest.write_text(content)
    np.save("data/raw.npy", np.concatenate(signals))
    np.save("data/ms.npy", np.concatenate(times))
    Path("results/audit.json").write_text(json.dumps(stats, indent=2))
    print(str(stats)[:1500])


if __name__ == "__main__":
    audit()
