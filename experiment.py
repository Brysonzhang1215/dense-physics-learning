import json, time, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

out = Path("results")
device = "cuda" if torch.cuda.is_available() else "cpu"


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(72, 128, batch_first=True)
        self.head = nn.Sequential(nn.Linear(129, 128), nn.GELU(), nn.Linear(128, 72))
        self.register_buffer("k", torch.arange(1, 11).view(1, 10, 1) / 50)

    def forward(self, x):
        h = self.gru(x)[1].transpose(0, 1)
        return self.head(
            torch.cat([h.expand(-1, 10, -1), self.k.expand(len(x), -1, -1)], 2)
        )


def indices(rows, split, frames=False):
    return torch.from_numpy(
        np.concatenate(
            [
                np.arange(r["start"], r["start"] + r["n" if frames else "windows"])
                for r in rows
                if r["split"] in split
            ]
        )
    ).to(device)


def normalize(raw, rows, split):
    sd, mu = torch.std_mean(
        raw[indices(rows, split, True)].double(), dim=0, unbiased=False
    )
    return (raw - mu.float()) / sd.clamp_min(1e-8).float(), mu, sd


def batches(data, idx, size=1024):
    offsets = torch.arange(60, device=data.device)
    for ids in idx.split(size):
        z = data[ids[:, None] + offsets]
        yield z[:, :50], z[:, 50:]


def persist(x):
    return x[:, -1:].expand(-1, 10, -1)


def velocity(x):
    return (
        persist(x)
        + (x[:, -1:] - x[:, -2:-1])
        * torch.arange(1, 11, device=x.device)[None, :, None]
    )


@torch.no_grad()
def score(fn, data, idx):
    errors = []
    for x, y in batches(data, idx):
        e = fn(x) - y
        errors.append(
            torch.cat(
                [
                    e.square().mean((1, 2))[:, None],
                    e.abs().mean((1, 2))[:, None],
                    e.square().mean(2),
                    e.reshape(len(e), -1, 3).square().mean(1),
                ],
                1,
            )
        )
    values = torch.cat(errors).cpu().numpy()
    m = values.astype("d").mean(0)
    return (
        dict(mse=m[0], mae=m[1], lead=m[2:12].tolist(), xyz=m[12:].tolist()),
        values[:, 0],
    )


def ridge(data, idx):
    gram = torch.zeros(3601, 3601, dtype=torch.float64, device=device)
    cross = gram[:, :720].clone()
    for x, y in batches(data, idx, 4096):
        a = torch.cat([x.flatten(1), x.new_ones(len(x), 1)], 1).double()
        gram.addmm_(a.T, a)
        cross.addmm_(a.T, y.flatten(1).double())

    def fit(alpha):
        mat = gram.clone()
        mat.diagonal()[:-1].add_(alpha)
        w = torch.cholesky_solve(cross, torch.linalg.cholesky(mat)).float()
        return lambda x: (x.flatten(1) @ w[:-1] + w[-1]).view(-1, 10, 72)

    return fit


def load():
    return torch.from_numpy(np.load("data/raw.npy")).to(device), json.loads(
        (out / "manifest.json").read_text()
    )


def validate_linear():
    raw, rows = load()
    data, _, _ = normalize(raw, rows, ["train"])
    val = indices(rows, ["val"])
    stats = {}
    for name, fn in [("persistence", persist), ("velocity", velocity)]:
        stats[name] = score(fn, data, val)[0]
        print(name, stats[name]["mse"], flush=True)
    fit = ridge(data, indices(rows, ["train"]))
    for a in [1, 100, 10000]:
        stats[str(a)] = score(fit(a), data, val)[0]
        print(a, stats[str(a)]["mse"], flush=True)
    (out / "linear.json").write_text(json.dumps(stats, indent=2))


def sync():
    if device == "cuda":
        torch.cuda.synchronize()


def train(kind, raw, rows, epochs=None):
    torch.manual_seed(42)
    model = (
        GRU()
        if kind == "gru"
        else nn.Sequential(
            nn.Flatten(),
            nn.Linear(3600, 128),
            nn.GELU(),
            nn.Linear(128, 720),
            nn.Unflatten(1, (10, 72)),
        )
    )
    model = model.to(device)
    if kind == "gru":
        assert sum(p.numel() for p in model.parameters()) == 103496
    stage = kind + ("_final" if epochs else "_inner")
    split = ["train", "val"] if epochs else ["train"]
    data, mu, sd = normalize(raw, rows, split)
    idx = indices(rows, split)
    val = indices(rows, ["val"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    best = float("inf")
    chosen = 0
    log = (out / (stage + ".jsonl")).open("w")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, (epochs or 100) + 1):
        model.train()
        sync()
        start = time.perf_counter()
        total = data.new_zeros(())
        for x, y in batches(data, idx[torch.randperm(len(idx), device=device)], 256):
            opt.zero_grad(set_to_none=True)
            loss = (model(x) - y).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(x)
        sync()
        duration = time.perf_counter() - start
        metrics = dict(
            epoch=ep,
            seconds=duration,
            windows_s=len(idx) / duration,
            train_mse=total.item() / len(idx),
        )
        if device == "cuda":
            metrics.update(peak_bytes=torch.cuda.max_memory_allocated())
        model.eval()
        if not epochs:
            metrics["val"] = score(model, data, val)[0]
            if metrics["val"]["mse"] < best:
                chosen = ep
                best = metrics["val"]["mse"]
        if ep == (epochs or chosen):
            torch.save(
                dict(model=model.state_dict(), epoch=ep, mean=mu, sd=sd),
                out / (stage + ".pt"),
            )
        print(json.dumps(metrics), file=log, flush=True)
        print(
            stage,
            ep,
            round(duration, 3),
            metrics["train_mse"],
            metrics.get("val", {}).get("mse"),
            flush=True,
        )
        if not epochs and ep - chosen >= 10:
            break
    log.close()
    return chosen


def sanity():
    torch.manual_seed(42)
    m = GRU().to(device)
    x = torch.randn(32, 50, 72, device=device)
    y = torch.randn(32, 10, 72, device=device)
    opt = torch.optim.AdamW(m.parameters())
    for i in range(10):
        opt.zero_grad()
        loss = (m(x) - y).square().mean()
        if not i:
            first = loss.item()
        loss.backward()
        opt.step()
    assert loss.item() < first
    print(
        "sanity",
        device,
        sum(p.numel() for p in m.parameters()),
        first,
        loss.item(),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "sanity":
        sanity()
    elif sys.argv[1] == "linear":
        validate_linear()
    elif sys.argv[1] == "run":
        assert device == "cuda" and "5090" in torch.cuda.get_device_name()
        print(torch.cuda.get_device_name(), torch.__version__, flush=True)
        sanity()
        raw, rows = load()
        for kind in ["gru", "mlp"]:
            chosen = train(kind, raw, rows)
            train(kind, raw, rows, chosen)
