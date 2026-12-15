"""Shared local dynamics and low-rank joint attention for 30→50 tactile forecasting."""

import torch
from torch import nn
from torch.nn import functional as F


class JointBlock(nn.Module):
    """Bidirectional attention over every observed taxel × time patch."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(48)
        self.qkv = nn.Linear(48, 144)
        self.output = nn.Sequential(nn.Linear(48, 48), nn.Dropout(0.08))
        self.ff = nn.Sequential(
            nn.LayerNorm(48),
            nn.Linear(48, 96),
            nn.GELU(),
            nn.Linear(96, 48),
            nn.Dropout(0.08),
        )

    def forward(self, z):
        b, n, _ = z.shape
        q, k, v = (
            self.qkv(self.norm(z))
            .reshape(b, n, 3, 3, 16)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        z = z + self.output(
            F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, 48)
        )
        return z + self.ff(z)


def zero_head(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class PatchTransformer(nn.Module):
    """Separate high-frequency channel forecasts from a joint correction over 144 tokens."""

    def __init__(self, depth=1):
        super().__init__()
        self.patch = nn.Linear(5, 16)
        self.state = nn.Linear(2, 16)
        self.position = nn.Parameter(torch.randn(1, 1, 1, 6, 16) * 0.02)
        self.global_blocks = nn.Sequential(
            *(JointBlock() for _ in range(depth)), nn.LayerNorm(48)
        )
        self.local = nn.Sequential(
            nn.Linear(31, 64),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(64, 64),
            nn.GELU(),
            zero_head(nn.Linear(64, 50)),
        )
        self.linear = zero_head(nn.Linear(29, 50, bias=False))
        self.readout = nn.Sequential(nn.Dropout(0.08), zero_head(nn.Linear(96, 12)))
        # 12 temporal knots, expanded to the same 50 forecast leads for all channels.
        basis = F.interpolate(
            torch.eye(12)[None], size=50, mode="linear", align_corners=True
        )
        self.register_buffer("basis", basis[0])

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (30, 72) or not len(x):
            raise ValueError("Expected a nonempty [B,30,72] history")
        b = len(x)
        d = x.diff(dim=1).transpose(1, 2).contiguous()
        rms = (d.square().mean(-1, keepdim=True) + 1.0e-6).sqrt()
        signals = d / rms
        state = torch.cat(
            (torch.asinh(x[:, -1, :, None] / 2), torch.log(rms * 50) / 3), dim=-1
        )
        local = self.local(torch.cat((signals, state), dim=-1))
        clips = F.pad(signals, (1, 0)).reshape(b, 24, 3, 6, 5)
        z = (
            self.patch(clips)
            + self.position
            + self.state(state).reshape(b, 24, 3, 1, 16)
        )
        z = z.transpose(2, 3).reshape(b, 144, 48)
        z = self.global_blocks(z).reshape(b, 24, 6, 3, 16).transpose(2, 3)
        joint = self.readout(z.reshape(b, 72, 96)) @ self.basis
        return x[:, -1:] + (self.linear(d) + rms * (local + joint)).transpose(1, 2)


def build(kind):
    if kind in ("patch", "depth"):
        return PatchTransformer(2 if kind == "depth" else 1)
    if kind in ("channel", "robust"):
        from transfer_channel import ChannelTransformer

        return ChannelTransformer()
    raise ValueError(kind)
