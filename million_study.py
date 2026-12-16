"""One million trainable parameters, 30 observations and 50 forecasts."""

from pathlib import Path

from capacity_study import CapacityStudy, model as model

ROOT = Path("million_results")
WIDTH = 264
PARAMS = 1_000_000
HIDDEN = dict(local_hidden=312, ff_hidden=520, context_hidden=324)
RECIPES = {
    "control": dict(
        peak_lr=0.001, ema_decay=0, gain_sd=0, model=dict(**HIDDEN, dropout=0.10)
    ),
    "ema": dict(
        peak_lr=0.0004, ema_decay=0.995, gain_sd=0, model=dict(**HIDDEN, dropout=0.10)
    ),
    "gain": dict(
        peak_lr=0.0004,
        ema_decay=0.995,
        gain_sd=0.30,
        model=dict(**HIDDEN, dropout=0.20),
    ),
}

STUDY = CapacityStudy(ROOT, WIDTH, PARAMS, RECIPES)
folder = STUDY.folder
validate = STUDY.validate
train = STUDY.train
lock = STUDY.lock
score = STUDY.score

if __name__ == "__main__":
    STUDY.cli(__doc__)
