"""Channel-independent patch Transformer for multi-step tactile forecasts."""

import torch
from torch import nn
from torch.nn import functional as F


class TactileTransformer(nn.Module):
    """One pre-normalised encoder block. All tokens precede the forecast origin."""

    def __init__(self, context=30, horizon=10, width=24):
        super().__init__()
        if context % 5 or width % 3:
            raise ValueError("Context must be divisible by 5 and width by 3")
        self.tokens = context // 5
        self.width = width
        self.embed = nn.Linear(5, width)
        self.position = nn.Parameter(torch.randn(1, self.tokens, width) * 0.02)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )
        self.readout = nn.Linear(self.tokens * width, horizon)
        self.linear = nn.Linear(context - 1, horizon, bias=False)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def _predict(self, x, use_attention, linear_only):
        b, t, c = x.shape
        diff = x.diff(dim=1).transpose(1, 2).contiguous()
        change = self.linear(diff)
        if not linear_only:
            rms = (diff.square().mean(-1, keepdim=True) + 1e-6).sqrt()
            tokens = F.pad(diff / rms, (1, 0)).reshape(b * c, self.tokens, 5)
            z = self.embed(tokens) + self.position
            if use_attention:
                qkv = self.qkv(self.norm(z)).view(
                    b * c, self.tokens, 3, 3, self.width // 3
                )
                q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
                mixed = F.scaled_dot_product_attention(q, k, v)
                z = z + self.project(
                    mixed.transpose(1, 2).reshape(b * c, self.tokens, self.width)
                )
            z = z + self.ff(z)
            change = change + rms * self.readout(z.flatten(1)).reshape(b, c, -1)
        return x[:, -1:] + change.transpose(1, 2)

    def forward(self, x, *, use_attention=True, linear_only=False):
        if x.ndim != 3 or x.shape[1:] != (self.tokens * 5, 72):
            raise ValueError("Expected [batch, context, 72]")
        # Keep evaluation under the CUDA kernel batch limit after stacking channels.
        return torch.cat(
            [self._predict(part, use_attention, linear_only) for part in x.split(256)]
        )
