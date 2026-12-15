"""Conditional 30→30 and 30→50 comparisons after the T1 and T3 information ablations."""

from torch import nn

from axis_models import AxisAttention, TactileVariant, attend


def pack_taxels(z):
    """[B*72, 6, 24] → [B*3*6, 24, 24] in axis, patch, taxel, feature order."""
    return z.reshape(-1, 24, 3, 6, 24).permute(0, 2, 3, 1, 4).reshape(-1, 24, 24)


def unpack_taxels(z):
    """Restore the taxel-major XYZ channels and their original temporal tokens."""
    return z.reshape(-1, 3, 6, 24, 24).permute(0, 3, 1, 2, 4).reshape(-1, 6, 24)


class TaxelAttention(AxisAttention):
    """T2. Same pre-norm residual weights and zero output initialisation as T1."""

    def forward(self, z):
        mixed = attend(pack_taxels(z), self.norm, self.qkv, self.project)
        return unpack_taxels(mixed)


class SecondTemporalBlock(nn.Module):
    """T4. A freshly initialised copy of the baseline temporal architecture."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(24)
        self.qkv = nn.Linear(24, 72)
        self.project = nn.Linear(24, 24)
        self.ff = nn.Sequential(
            nn.LayerNorm(24), nn.Linear(24, 48), nn.GELU(), nn.Linear(48, 24)
        )

    def forward(self, z):
        z = attend(z, self.norm, self.qkv, self.project)
        return z + self.ff(z)


class RecurrentReadout(nn.Module):
    """T5. Autonomous GRU predicts all RMS-scaled residuals from observed tokens."""

    def __init__(self, horizon=30):
        super().__init__()
        self.horizon = horizon
        self.initial = nn.Linear(6 * 24, 16)
        # The only input is a constant 1. Its weights serve as gate biases.
        # Start the update gate near sigmoid(2) to retain memory early in training.
        self.transition = nn.GRU(1, 16, bias=False)
        nn.init.constant_(self.transition.weight_ih_l0[16:32], 2.0)
        self.output = nn.Linear(16, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def rollout(self, tokens):
        """[B*72, 144] → [horizon, B*72, 16]. Each GRU update preserves [-1, 1]."""
        h0 = self.initial(tokens).tanh().unsqueeze(0)
        ones = tokens.new_ones((self.horizon, len(tokens), 1))
        states, _ = self.transition(ones, h0)
        return states

    def forward(self, tokens):
        # Each output is relative to the last observation, with no accumulation.
        return self.output(self.rollout(tokens)).squeeze(-1).transpose(0, 1)


def build_extension(kind, horizon=30):
    if kind not in ("t2", "t4", "t5"):
        raise ValueError(kind)
    model = TactileVariant(mixing=False, state=False, horizon=horizon)
    # Reuse the existing post-encoder slot so every variant shares the exact
    # same tokenisation, first temporal block, RMS scale and linear residual.
    if kind == "t2":
        model.axis = TaxelAttention()
    elif kind == "t4":
        model.axis = SecondTemporalBlock()
    else:
        model.readout = RecurrentReadout(horizon)
    return model
