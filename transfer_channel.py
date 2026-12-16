"""A taxel-permutation-equivariant Transformer with one token per XYZ channel."""

import torch
from torch import nn
from torch.nn import functional as F


class ChannelTransformer(nn.Module):
    """Forecast 50 frames of tactile readings from 30 standardised observations."""

    width = 48
    dropout = 0.10

    def __init__(self, *, physics=False):
        super().__init__()
        self.embed = nn.Linear(31, 48)
        self.axis = nn.Parameter(torch.randn(1, 1, 3, 48) * 0.02)
        self.local = nn.Sequential(
            nn.LayerNorm(48),
            nn.Flatten(start_dim=2),
            nn.Linear(144, 48),
            nn.GELU(),
            nn.Linear(48, 48),
            nn.Dropout(self.dropout),
        )
        self.norm = nn.LayerNorm(48)
        self.qkv = nn.Linear(48, 144)
        self.project = nn.Sequential(nn.Linear(48, 48), nn.Dropout(self.dropout))
        self.ff = nn.Sequential(
            nn.LayerNorm(48),
            nn.Linear(48, 96),
            nn.GELU(),
            nn.Linear(96, 48),
            nn.Dropout(self.dropout),
        )
        self.output = nn.Sequential(nn.LayerNorm(48), nn.Dropout(self.dropout))
        self.readout = nn.Linear(48, 50)
        self.linear = nn.Linear(29, 50, bias=False)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

        self.physics = (
            nn.Sequential(nn.Linear(8, 48), nn.GELU(), nn.Linear(48, 48))
            if physics
            else None
        )

    def forward(self, x, context=None):
        if x.ndim != 3 or x.shape[1:] != (30, 72) or not len(x):
            raise ValueError("Expected [nonempty batch, 30, 72]")
        b = len(x)
        diff = x.diff(dim=1).transpose(1, 2).contiguous()
        rms = (diff.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        # Bound absolute state and compress the scale of the observed motion.
        state = (0.5 * x[:, -1].asinh()).tanh().unsqueeze(-1)
        features = torch.cat((diff / rms, state, 0.25 * rms.log()), dim=-1)
        xyz = self.embed(features).reshape(b, 24, 3, 48) + self.axis
        # Each channel keeps its token and gets shared context from its triplet.
        z = (xyz + self.local(xyz).unsqueeze(2)).flatten(1, 2)
        if self.physics is not None:
            if context is None or context.shape != (b, 8):
                raise ValueError(
                    "Expected one [mass, H, L, W, x/L, y/H, sin, cos] per sample"
                )
            z = torch.cat((z, self.physics(context).unsqueeze(1)), dim=1)
        elif context is not None:
            raise ValueError("Enable physics to use grasp context")
        qkv = self.qkv(self.norm(z)).reshape(b, z.size(1), 3, 3, 16)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        mixed = F.scaled_dot_product_attention(q[:, :, :72], k, v)
        z = z[:, :72] + self.project(mixed.transpose(1, 2).reshape(b, 72, 48))
        z = z + self.ff(z)
        change = self.linear(diff) + rms * self.readout(self.output(z))
        return x[:, -1:] + change.transpose(1, 2)
