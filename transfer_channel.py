"""A taxel-permutation-equivariant Transformer with one token per XYZ channel."""

import torch
from torch import nn
from torch.nn import functional as F


class ChannelTransformer(nn.Module):
    """Forecast 50 frames of tactile readings from 30 standardised observations."""

    width = 48
    dropout = 0.10

    def __init__(
        self,
        *,
        physics=False,
        width=48,
        local_hidden=None,
        ff_hidden=None,
        context_hidden=None,
        dropout=0.10,
    ):
        super().__init__()
        if type(width) is not int or width < 3 or width % 3:
            raise ValueError("Width must be a positive multiple of three heads")
        self.width = width
        self.dropout = dropout
        local_hidden = width if local_hidden is None else local_hidden
        ff_hidden = 2 * width if ff_hidden is None else ff_hidden
        context_hidden = width if context_hidden is None else context_hidden
        self.embed = nn.Linear(31, width)
        self.axis = nn.Parameter(torch.randn(1, 1, 3, width) * 0.02)
        self.local = nn.Sequential(
            nn.LayerNorm(width),
            nn.Flatten(start_dim=2),
            nn.Linear(3 * width, local_hidden),
            nn.GELU(),
            nn.Linear(local_hidden, width),
            nn.Dropout(self.dropout),
        )
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Sequential(nn.Linear(width, width), nn.Dropout(self.dropout))
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, ff_hidden),
            nn.GELU(),
            nn.Linear(ff_hidden, width),
            nn.Dropout(self.dropout),
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Dropout(self.dropout))
        self.readout = nn.Linear(width, 50)
        self.linear = nn.Linear(29, 50, bias=False)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

        self.physics = (
            nn.Sequential(
                nn.Linear(8, context_hidden),
                nn.GELU(),
                nn.Linear(context_hidden, width),
            )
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
        xyz = self.embed(features).reshape(b, 24, 3, self.width) + self.axis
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
        qkv = self.qkv(self.norm(z)).reshape(b, z.size(1), 3, 3, self.width // 3)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        mixed = F.scaled_dot_product_attention(q[:, :, :72], k, v)
        z = z[:, :72] + self.project(mixed.transpose(1, 2).reshape(b, 72, self.width))
        z = z + self.ff(z)
        change = self.linear(diff) + rms * self.readout(self.output(z))
        return x[:, -1:] + change.transpose(1, 2)
