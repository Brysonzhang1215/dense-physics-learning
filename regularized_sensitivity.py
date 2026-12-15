"""Check the original model's sensitivity to large state inputs on validation only."""

from torch import nn
from regularized_validation import ROOT, restore, SEEDS, diagnostic, preflight, write
from run import D, check


class ClipState(nn.Module):
    def forward(self, x):
        return x.clamp(-3.0, 3.0)


def main():
    check(D == "cpu", "CPU validation only")
    _, _, data, mu, sd, _, val = preflight()
    records = {}
    for seed in SEEDS:
        net, _, _, digest = restore(seed, "original", mu, sd)
        # Only the input projection sees clipped last levels. The predicted
        # residual still adds to the original, unmodified last measurement.
        net.state = nn.Sequential(ClipState(), net.state)
        score = diagnostic(net.eval(), data, val, sd)
        records[str(seed)] = dict(checkpoint_sha256=digest, validation=score)
        print(
            seed, score["mse"], score["mse_without_y12"], score["raw_rmse"], flush=True
        )
    write(ROOT / "clipped_validation.json", records)


if __name__ == "__main__":
    main()
