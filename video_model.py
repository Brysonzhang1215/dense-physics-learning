"""Joint tactile video Transformer for 30 observed and 50 future frames."""

import torch
from torch import nn
from torch.nn import functional as F


def xyz_patches(normalized):
    """[B,72,29] → [B,24,6,15], with XYZ adjacent for each frame in a patch."""
    batch = normalized.shape[0]
    frames = F.pad(normalized, (1, 0)).reshape(batch, 24, 3, 6, 5)
    return frames.permute(0, 1, 3, 4, 2).reshape(batch, 24, 6, 15)


class VideoBlock(nn.Module):
    """Four attention heads over the complete history of all 24 taxels."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 192)
        self.project = nn.Linear(64, 64)
        self.ff = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64)
        )

    def forward(self, z):
        batch, length, _ = z.shape
        qkv = self.qkv(self.norm(z)).reshape(batch, length, 3, 4, 16)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        mixed = F.scaled_dot_product_attention(q, k, v)
        z = z + self.project(mixed.transpose(1, 2).reshape(batch, length, 64))
        return z + self.ff(z)


class VideoTransformer(nn.Module):
    """Encode six observed XYZ patches per taxel and predict 50 XYZ changes."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(15, 64)
        self.taxel = nn.Parameter(torch.randn(1, 24, 1, 64) * 0.02)
        self.position = nn.Parameter(torch.randn(1, 1, 6, 64) * 0.02)
        self.state = nn.Linear(3, 64)
        self.blocks = nn.Sequential(VideoBlock(), VideoBlock())
        self.readout = nn.Linear(384, 150)
        self.linear = nn.Linear(29, 50, bias=False)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        nn.init.zeros_(self.linear.weight)

    def forecast_xyz(self, x):
        """Map standardised [B,30,72] histories to [B,50,24,3] readings."""
        if x.ndim != 3 or x.shape[1:] != (30, 72) or not len(x):
            raise ValueError("Expected [nonempty batch, 30, 72]")
        batch = len(x)
        diff = x.diff(dim=1).transpose(1, 2).contiguous()
        rms = (diff.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        last = x[:, -1].reshape(batch, 24, 3)
        z = self.embed(xyz_patches(diff / rms))
        z = z + self.taxel + self.position + self.state(last).unsqueeze(2)
        # Token 6 * taxel + patch. The only inputs are the 30 observed frames.
        z = self.blocks(z.flatten(1, 2)).reshape(batch, 24, 384)
        joint = self.readout(z).reshape(batch, 24, 50, 3).transpose(1, 2)
        linear = self.linear(diff).transpose(1, 2).reshape(batch, 50, 24, 3)
        change = linear + rms.reshape(batch, 1, 24, 3) * joint
        return last.unsqueeze(1) + change

    def forward(self, x):
        """Preserve the trainer's taxel-major [B,50,72] interface."""
        return self.forecast_xyz(x).flatten(2)
