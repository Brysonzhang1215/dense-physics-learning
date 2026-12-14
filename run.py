"""Run one of the frozen DENSE configurations. See RUNS.md."""

import hashlib, json, sys, time, os
from pathlib import Path
import torch
import numpy as np
from torch import nn

D = "cuda" if torch.cuda.is_available() else "cpu"
RATE = 1.39
CONFIG = {"A": (50, 25), "B": (30, 10)}
ROOT = Path("results")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def write(p, v):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v, indent=2, allow_nan=False))
    tmp.replace(p)


class Model(nn.Module):
    def __init__(self, h, mlp=False):
        super().__init__()
        self.h = h
        self.mlp = mlp
        if mlp:
            self.net = nn.Sequential(
                nn.Linear((50 if h == 25 else 30) * 72, 128),
                nn.GELU(),
                nn.Linear(128, h * 72),
            )
        else:
            self.gru = nn.GRU(72, 128, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(129, 128), nn.GELU(), nn.Linear(128, 72)
            )
            self.register_buffer("k", torch.arange(1, h + 1).view(1, h, 1) / 50)

    def forward(self, x):
        if self.mlp:
            return self.net(x.flatten(1)).view(len(x), self.h, 72)
        hidden = self.gru(x)[1].transpose(0, 1)
        return self.head(
            torch.cat([hidden.expand(-1, self.h, -1), self.k.expand(len(x), -1, -1)], 2)
        )


def starts(rows, split, i, h):
    return torch.from_numpy(
        np.concatenate(
            [
                np.arange(r["start"], r["start"] + max(0, r["n"] - i - h + 1))
                for r in rows
                if r["split"] in split
            ]
        )
    ).to(D)


def batch(data, idx, i, h):
    z = data[idx[:, None] + torch.arange(i + h, device=data.device)]
    return z[:, :i], z[:, i:]


def persistence(x, h):
    return x[:, -1:].expand(-1, h, -1)


def velocity(x, h):
    return (
        persistence(x, h)
        + (x[:, -1:] - x[:, -2:-1])
        * torch.arange(1, h + 1, device=x.device)[None, :, None]
    )


def scale(raw, rows, split):
    sd, mu = torch.std_mean(
        raw[starts(rows, split, 1, 0)].double(), dim=0, unbiased=False
    )
    sd = torch.where(sd < 1e-6, 1.0, sd)
    data = (raw - mu.float()) / sd.float()
    check(torch.isfinite(data).all() and torch.isfinite(sd).all(), "scaler")
    return data, mu, sd


def load():
    source = Path("data/raw.npy")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    check(
        digest == "888b7860db95ca6da8d6c98e43a75be521706b5a45969df90adf39d45567faa9",
        "dataset hash",
    )
    f = ROOT / "manifest.json"
    rows = json.loads(f.read_text())
    groups = {}
    offset = 0
    for r in rows:
        key = (
            "wood" if r["object"].startswith("woodBar") else r["object"],
            r["x"],
            r["y"],
        )
        check(groups.setdefault(key, r["split"]) == r["split"], "position leakage")
        check((r["object"] == "metalBar") == (r["split"] == "B"), "object leakage")
        check(
            r["start"] == offset and r["n"] >= 75 and not r["nonpositive"],
            "trial boundary",
        )
        offset += r["n"]
    raw = torch.from_numpy(np.load(source)).to(D)
    check(
        len(set(r["id"] for r in rows)) == len(rows) == 3755
        and raw.shape == (offset, 72),
        "inventory",
    )
    return raw, rows, hashlib.sha256(f.read_bytes()).hexdigest()


def save(path, m, opt, ep, step, meta, mu, sd):
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            model=m.state_dict(),
            optimizer=opt.state_dict(),
            epoch=ep,
            step=step,
            config=meta,
            mean=mu,
            sd=sd,
            rng=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state() if D == "cuda" else None,
        ),
        tmp,
    )
    tmp.replace(path)


def resume(path, m, opt, meta, mu, sd):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(
        meta == state["config"]
        and torch.equal(mu.cpu(), state["mean"])
        and torch.equal(sd.cpu(), state["sd"]),
        "checkpoint mismatch",
    )
    m.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if D == "cuda":
        torch.cuda.set_rng_state(state["gpu"])
    return state["epoch"], state["step"]


def sync():
    if D == "cuda":
        torch.cuda.synchronize()


def diagnostic(folder, m, x, y, opt, meta, mu, sd, *, max_steps=400):
    initial = next(m.parameters()).detach().clone()
    for j in range(max_steps):
        opt.zero_grad()
        pred = m(x)
        check(pred.shape == y.shape and torch.isfinite(pred).all(), "prediction")
        loss = (pred - y).square().mean()
        if not j:
            first = loss.item()
            np.testing.assert_allclose(
                first,
                np.mean((pred.detach().cpu().numpy() - y.cpu().numpy()) ** 2),
                rtol=1e-5,
            )
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if loss.item() < 0.1 * first:
            break
    check(
        loss.item() < 0.1 * first and not torch.equal(initial, next(m.parameters())),
        "overfit",
    )
    m.eval()
    ref = m(x).detach()
    path = folder / "check.pt"
    save(path, m, opt, 1, j + 1, meta, mu, sd)
    rnd = torch.rand(4, device=D)

    def advance():
        m.train()
        opt.zero_grad()
        (m(x) - y).square().mean().backward()
        opt.step()
        m.eval()
        return m(x).detach()

    after = advance()
    check(resume(path, m, opt, meta, mu, sd) == (1, j + 1), "step")
    check(torch.equal(rnd, torch.rand(4, device=D)), "rng")
    torch.testing.assert_close(ref, m(x))
    torch.testing.assert_close(after, advance())
    write(
        folder / "sanity.json",
        dict(
            first=first,
            last=loss.item(),
            steps=j + 1,
            parameters=sum(p.numel() for p in m.parameters()),
            resume=True,
        ),
    )


def metrics(e):
    return torch.stack([e.square().sum((0, 2)), e.abs().sum((0, 2))])


def summary(t, n):
    a = t.cpu().double().numpy() / (n * 72)
    check(np.isfinite(a).all(), "nonfinite metrics")
    return dict(
        mse=a[0].mean(), mae=a[1].mean(), lead_mse=a[0].tolist(), lead_mae=a[1].tolist()
    )


@torch.no_grad()
def evaluate(data, idx, i, h, fn):
    return summary(
        sum(
            metrics(fn(x) - y)
            for ids in idx.split(1024)
            for x, y in [batch(data, ids, i, h)]
        ),
        len(idx),
    )


def run(key, mode, kind="gru", epochs=0):
    torch.manual_seed(42)
    i, h = CONFIG[key]
    folder = ROOT / key
    folder.mkdir(exist_ok=True)
    raw, rows, sha = load()
    split = ["train", "val"] if epochs else ["train"]
    data, mu, sd = scale(raw, rows, split)
    idx = starts(rows, split, i, h)
    val = starts(rows, ["val"], i, h)
    m = Model(h, kind == "mlp").to(D)
    params = sum(p.numel() for p in m.parameters())
    if kind == "gru":
        check(params == 103496, "parameter count")
    opt = torch.optim.AdamW(
        m.parameters(), lr=0.001, weight_decay=0 if mode == "check" else 0.0001
    )
    stage = kind + ("_final" if epochs else "_inner")
    meta = dict(
        key=key,
        stage=stage,
        manifest=sha,
        context=i,
        horizon=h,
        seed=42,
        batch=256,
        params=params,
        precision="fp32",
        windows={s: len(starts(rows, [s], i, h)) for s in ["train", "val", "A", "B"]},
    )
    if mode == "check":
        write(folder / "config.json", meta)
        return diagnostic(
            folder, m, *batch(data, idx[:: len(idx) // 8][:8], i, h), opt, meta, mu, sd
        )
    bench = mode in ["solo", "pair"]
    if not bench:
        for gate in ["sanity", "solo", "pair"]:
            check((folder / (gate + ".json")).exists(), gate)
    if D == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best = float("inf")
    chosen = step = 0
    if not bench and not epochs:
        write(
            folder / "persistence.json",
            {
                s: evaluate(data, v, i, h, lambda x: persistence(x, h))
                for s, v in [("train", idx), ("val", val)]
            },
        )
    if bench:
        for j in range(20):
            x, y = batch(data, idx[:256], i, h)
            m.train()
            opt.zero_grad()
            (m(x) - y).square().mean().backward()
            opt.step()
            m.eval()
        if mode == "pair":
            (folder / "ready").touch()
            until = time.time() + 90
            while not all((ROOT / k / "ready").exists() for k in CONFIG):
                check(time.time() < until, "benchmark timeout")
                time.sleep(0.02)
    start = time.time()
    log = (folder / (stage + ".jsonl")).open("w") if not bench else None
    for ep in range(1, 2 if bench else (epochs or 100) + 1):
        m.train()
        sync()
        t = time.time()
        ids = idx[torch.randperm(len(idx), device=D)]
        if bench:
            ids = ids[: 1024 * 256]
        sums = torch.zeros(2, h, device=D, dtype=torch.float64)
        norms = []
        count = 0
        fetch = 0
        for b in ids.split(256):
            try:
                tick = time.perf_counter()
                x, y = batch(data, b, i, h)
                fetch += time.perf_counter() - tick
                opt.zero_grad(set_to_none=True)
                pred = m(x)
                check(pred.shape == y.shape, "misaligned")
                err = pred - y
                loss = err.square().mean()
                loss.backward()
                norms.append(
                    nn.utils.clip_grad_norm_(
                        m.parameters(), 1.0, error_if_nonfinite=True
                    )
                )
                opt.step()
                sums += metrics(err.detach())
                count += len(b)
                step += 1
                if step % 100 == 0:
                    check(
                        time.time() < float(os.environ.get("STOP_AT", "inf")),
                        "rental deadline",
                    )
                    check(
                        all(torch.isfinite(p).all() for p in m.parameters()),
                        "invalid weights",
                    )
            except Exception as exc:
                write(
                    folder / "failure.json",
                    dict(stage=stage, step=step, starts=b.tolist(), error=str(exc)),
                )
                raise
        sync()
        seconds = time.time() - t
        check(count == len(ids), "coverage")
        norm = torch.stack(norms)
        record = dict(
            epoch=ep,
            examples=count,
            updates=len(norms),
            step=step,
            seconds=seconds,
            windows_s=count / seconds,
            fetch_host_fraction=fetch / seconds,
            lr=opt.param_groups[0]["lr"],
            grad_norm=norm.mean().item(),
            clip_fraction=(norm > 1).float().mean().item(),
            peak_bytes=torch.cuda.max_memory_allocated() if D == "cuda" else 0,
            train=summary(sums, count),
            epoch_usd=seconds * len(idx) / count * RATE / 3600,
            started=t,
            finished=time.time(),
        )
        if bench:
            write(folder / (mode + ".json"), record)
            print(key, mode, record["windows_s"], record["peak_bytes"])
            return
        m.eval()
        if not epochs:
            record["val"] = evaluate(data, val, i, h, m)
            if record["val"]["mse"] < best:
                best = record["val"]["mse"]
                chosen = ep
            record["best_epoch"] = chosen
        if ep == (epochs or chosen):
            save(folder / (stage + ".pt"), m, opt, ep, step, meta, mu, sd)
        record["elapsed_usd"] = (time.time() - start) * RATE / 3600
        print(json.dumps(record, allow_nan=False), file=log, flush=True)
        print(
            key,
            stage,
            ep,
            round(seconds, 3),
            record["train"]["mse"],
            record.get("val", {}).get("mse"),
            flush=True,
        )
        if not epochs and ep - chosen >= 10:
            break
    log.close()
    return chosen


if __name__ == "__main__":
    key, mode = sys.argv[1:3]
    if mode == "fit":
        for kind in ["gru", "mlp"]:
            n = run(key, mode, kind)
            run(key, mode, kind, n)
    else:
        run(key, mode)
