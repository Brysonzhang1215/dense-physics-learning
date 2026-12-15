"""Issue 3. Independent cross-axis and current-state ablations for 30→30 and 30→50."""

import torch
from torch import nn
from torch.nn import functional as F

from tactile_transformer import TactileTransformer


def pack_axes(z):
    """[B*72, 6, 24] → [B*24*6, 3, 24], one XYZ sequence per taxel and patch."""
    return z.reshape(-1, 24, 3, 6, 24).transpose(2, 3).reshape(-1, 3, 24)


def unpack_axes(z):
    """Restore the original taxel-major XYZ channel and patch order."""
    return z.reshape(-1, 24, 6, 3, 24).transpose(2, 3).reshape(-1, 6, 24)


def attend(z, norm, qkv, project):
    """Shared pre-norm residual attention operation, with three 8-wide heads."""
    n, length, width = z.shape
    q, k, v = qkv(norm(z)).view(n, length, 3, 3, 8).permute(2, 0, 3, 1, 4).unbind(0)
    mixed = F.scaled_dot_product_attention(q, k, v)
    return z + project(mixed.transpose(1, 2).reshape(n, length, width))


class AxisAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(24)
        self.qkv = nn.Linear(24, 72)
        self.project = nn.Linear(24, 24)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, z):
        return unpack_axes(attend(pack_axes(z), self.norm, self.qkv, self.project))


class TactileVariant(TactileTransformer):
    """The original temporal block and output heads, with optional new inputs."""

    def __init__(self, *, mixing, state, horizon=30):
        if horizon not in (30, 50):
            raise ValueError("Expected 30 or 50 forecast frames")
        # Build the entire baseline first to match its initial weights at a given seed.
        super().__init__(context=30, horizon=horizon, width=24)
        self.axis = AxisAttention() if mixing else None
        self.state = nn.Linear(1, 24) if state else None

    def _forecast(self, x, use_mixing, use_state):
        b = x.shape[0]
        diff = x.diff(dim=1).transpose(1, 2).contiguous()
        rms = (diff.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        patches = F.pad(diff / rms, (1, 0)).reshape(b * 72, 6, 5)
        z = self.embed(patches) + self.position
        if self.state is not None and use_state:
            z = z + self.state(x[:, -1].reshape(b * 72, 1, 1))
        z = attend(z, self.norm, self.qkv, self.project)
        z = z + self.ff(z)
        if self.axis is not None and use_mixing:
            z = self.axis(z)
        change = self.linear(diff) + rms * self.readout(z.flatten(1)).reshape(b, 72, -1)
        return x[:, -1:] + change.transpose(1, 2)

    def forward(self, x, *, use_mixing=True, use_state=True):
        if x.ndim != 3 or x.shape[1:] != (30, 72) or not len(x):
            raise ValueError("Expected [nonempty batch, 30, 72]")
        # At most 36,864 XYZ sequences per SDPA call, including full-split evaluation.
        if len(x) <= 256:
            return self._forecast(x, use_mixing, use_state)
        return torch.cat(
            [self._forecast(v, use_mixing, use_state) for v in x.split(256)]
        )


def build_variant(kind, horizon=30):
    if kind not in ("t1", "t3", "t13"):
        raise ValueError(kind)
    return TactileVariant(mixing=kind != "t3", state=kind != "t1", horizon=horizon)
