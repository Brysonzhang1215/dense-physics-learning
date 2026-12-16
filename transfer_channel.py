"""A taxel-permutation-equivariant Transformer with one token per XYZ channel."""

import torch
from torch import nn
from torch.nn import functional as F

Y12 = 3 * (12 - 1) + 1


def without_y12(x):
    """Drop sensor 12 Y from the last axis of an XYZ-ordered record."""
    if x.shape[-1] != 72:
        raise ValueError("Expected 72 channels before removing Y12")
    return torch.cat((x[..., :Y12], x[..., Y12 + 1 :]), dim=-1)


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
        remove_y12=False,
    ):
        super().__init__()
        if type(width) is not int or width < 3 or width % 3:
            raise ValueError("Width must be a positive multiple of three heads")
        self.width = width
        self.channels = 71 if remove_y12 else 72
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

    def channel_tokens(self, embedded):
        """Use the same local XYZ projection for both complete and partial sensors."""
        b = len(embedded)
        if self.channels == 72:
            xyz = embedded.reshape(b, 24, 3, self.width) + self.axis
            return (xyz + self.local(xyz).unsqueeze(2)).flatten(1, 2)

        # Pad only the shared triplet projection. Mask *after* affine LayerNorm
        # so neither the axis embedding nor a learned bias can fill the vacant slot.
        padded = torch.cat(
            (embedded[:, :Y12], embedded.new_zeros(b, 1, self.width), embedded[:, Y12:]),
            dim=1,
        )
        xyz = padded.reshape(b, 24, 3, self.width) + self.axis
        local = self.local[0](xyz)
        local[:, Y12 // 3, Y12 % 3] = 0
        for layer in list(self.local)[1:]:
            local = layer(local)
        z = (xyz + local.unsqueeze(2)).flatten(1, 2)
        return torch.cat((z[:, :Y12], z[:, Y12 + 1 :]), dim=1)

    def forward(self, x, context=None):
        n = self.channels
        if x.ndim != 3 or x.shape[1:] != (30, n) or not len(x):
            raise ValueError(f"Expected [nonempty batch, 30, {n}]")
        b = len(x)
        diff = x.diff(dim=1).transpose(1, 2).contiguous()
        rms = (diff.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        # Bound absolute state and compress the scale of the observed motion.
        state = (0.5 * x[:, -1].asinh()).tanh().unsqueeze(-1)
        features = torch.cat((diff / rms, state, 0.25 * rms.log()), dim=-1)
        # Each channel keeps its token and gets shared context from its triplet.
        z = self.channel_tokens(self.embed(features))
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
        mixed = F.scaled_dot_product_attention(q[:, :, :n], k, v)
        z = z[:, :n] + self.project(mixed.transpose(1, 2).reshape(b, n, self.width))
        z = z + self.ff(z)
        change = self.linear(diff) + rms * self.readout(self.output(z))
        return x[:, -1:] + change.transpose(1, 2)
