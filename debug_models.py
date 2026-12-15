"""Causal forecasts. Each model starts as exact last-observation persistence."""

import torch
from torch import nn
from run import Model


def zero(module):
    nn.init.zeros_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return module


class DeltaGRU(nn.Module):
    """Reuse the original GRU and head. Predict change from temporal increments."""

    def __init__(self, i, h, levels=False, width=128):
        super().__init__()
        self.levels = levels
        self.net = Model(h)
        if width != 128:
            self.net.gru = nn.GRU(72, width, batch_first=True)
            self.net.head = nn.Sequential(
                nn.Linear(width + 1, width), nn.GELU(), nn.Linear(width, 72)
            )
        zero(self.net.head[-1])
        self.register_buffer("ramp", torch.arange(1, h + 1).float().view(1, h, 1) / h)

    def forward(self, x):
        # Pad at the oldest observation to keep the original recurrent length.
        z = x if self.levels else torch.diff(x, dim=1, prepend=x[:, :1]) * 20
        return x[:, -1:] + self.ramp * self.net(z)


class SharedFilter(nn.Module):
    """The same temporal filter is applied to each of the 72 traces separately."""

    def __init__(self, i, h, nonlinear=True, width=64):
        super().__init__()
        self.linear = zero(nn.Linear(i - 1, h, bias=False))
        self.correction = (
            nn.Sequential(
                nn.Linear(i - 1, width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
                zero(nn.Linear(width, h)),
            )
            if nonlinear
            else None
        )

    def forward(self, x):
        d = x.diff(dim=1).transpose(1, 2).contiguous()
        delta = self.linear(d)
        if self.correction is not None:
            scale = (d.square().mean(-1, keepdim=True) + 1e-6).sqrt()
            delta = delta + scale * self.correction(d / scale)
        return x[:, -1:] + delta.transpose(1, 2)


class TraceGRU(nn.Module):
    """One recurrent encoder shared by all channels, using 5 increments per step."""

    def __init__(self, i, h, width):
        super().__init__()
        if i % 5:
            raise ValueError("use context divisible by 5")
        self.encoder = nn.GRU(5, width, batch_first=True)
        self.readout = zero(nn.Linear(width, h))

    def forward(self, x):
        b, t, c = x.shape
        d = torch.diff(x, dim=1, prepend=x[:, :1]).transpose(1, 2).contiguous()
        scale = (d.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        z = (d / scale).reshape(b * c, t // 5, 5)
        state = self.encoder(z)[1][0]
        delta = self.readout(state).view(b, c, -1) * scale
        return x[:, -1:] + delta.transpose(1, 2)


def build(kind, i, h, width=None):
    if kind in ("t1", "t3", "t13", "t2", "t4", "t5"):
        from axis_models import build_variant

        if i != 30 or h not in (30, 50) or width not in (None, 24):
            raise ValueError("Expected 30 inputs, 30 or 50 forecasts and width 24")
        if kind in ("t2", "t4", "t5"):
            from axis_extensions import build_extension

            return build_extension(kind, horizon=h)
        return build_variant(kind, horizon=h)
    if kind == "transformer":
        from tactile_transformer import TactileTransformer

        return TactileTransformer(i, h, width or 24)
    if kind == "tracegru":
        return TraceGRU(i, h, width or 16)
    if kind in ("gru", "level"):
        return DeltaGRU(i, h, levels=kind == "level", width=width or 128)
    if kind in ("linear", "shared"):
        return SharedFilter(i, h, kind == "shared", width=width or 64)
    raise ValueError(kind)
