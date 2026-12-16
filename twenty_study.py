"""Twenty million trainable parameters, 30 observations and 50 forecasts."""

from pathlib import Path

from capacity_study import CapacityStudy, model as model

ROOT = Path("twenty_results")
WIDTH = 1152
PARAMS = 20_000_000
RECIPES = {
    "scale": dict(
        peak_lr=0.001,
        ema_decay=0,
        gain_sd=0,
        model=dict(
            local_hidden=1672, ff_hidden=2176, context_hidden=1596, dropout=0.10
        ),
    )
}

STUDY = CapacityStudy(ROOT, WIDTH, PARAMS, RECIPES)
folder = STUDY.folder
validate = STUDY.validate
train = STUDY.train
lock = STUDY.lock
score = STUDY.score

if __name__ == "__main__":
    STUDY.cli(__doc__)
