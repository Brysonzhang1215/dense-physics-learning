"""Static trial metadata and multi-lag supervision for 30 -> 50 forecasts."""

import math

import torch
from torch.nn import functional as F

# Let's DENSE Table 1, doi:10.1038/s44182-025-00055-y. Grams, H/L/W in mm.
WOOD = (124, 50, 150, 40)
PROPERTIES = {
    "woodBar": WOOD,
    "woodBarPaper": WOOD,
    "woodBarTape": WOOD,
    "brush": (165, 95, 151, 76),
    "cokeCan": (356, 63, 92, 63),
    "pringlesCan": (47, 74, 251, 74),
    "metalBar": (159, 41, 101, 41),
}
LAGS = (1, 5, 10)
WEIGHTS = (0.3, 0.2, 0.1)


def features(row):
    mass, height, length, width = PROPERTIES[row["object"]]
    theta = math.radians(row["angle"])
    # Fixed unit scales also work if every training pose has the same angle.
    values = (
        mass / 100,
        height / 100,
        length / 100,
        width / 100,
        row["x"] / length,
        row["y"] / height,
        math.sin(theta),
        math.cos(theta),
    )
    if not all(map(math.isfinite, values)):
        raise ValueError("Invalid grasp pose")
    return values


def context_table(rows, data, roles):
    """Index by global start, independently of shuffle and overlapping windows."""
    table = torch.full((len(data), 8), float("nan"), dtype=data.dtype)
    for row in rows:
        if row["split"] in roles:
            start = row["start"]
            table[start : start + max(0, row["n"] - 79)] = torch.tensor(
                features(row), dtype=data.dtype
            )
    return table.to(data.device)


def differences(v, k):
    return v[:, k:] - v[:, :-k]


@torch.no_grad()
def lag_scales(data, train):
    """Match loss scales at persistence, using only actual training starts."""
    sums = torch.zeros(4, device=data.device, dtype=torch.float64)
    offsets = torch.arange(29, 80, device=data.device)
    for idx in train.split(512):
        v = data[idx[:, None] + offsets].double()
        sums[0] += (v[:, 1:] - v[:, :1]).square().mean() * len(idx)
        for j, k in enumerate(LAGS, 1):
            sums[j] += differences(v, k).square().mean() * len(idx)
    if not torch.isfinite(sums).all() or not len(train):
        raise ValueError("Invalid training scale data")
    means = sums / len(train)
    return (means[0] / means[1:].clamp_min(1e-8)).tolist()


def lag_loss(err, scales):
    # Difference of errors equals predicted change minus actual change.
    # The shared last observation has exactly zero error at lead zero.
    e = F.pad(err, (0, 0, 1, 0))
    return sum(
        w * scale * differences(e, k).square().mean()
        for k, w, scale in zip(LAGS, WEIGHTS, scales, strict=True)
    )
