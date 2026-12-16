"""Forecast 50 raw sensor frames with a single 20M Transformer."""

from million_forecast import load_forecaster
from twenty_study import STUDY


def forecaster(seed=42):
    """Return predict(observed, grasp) for one or more 30-frame windows."""
    return load_forecaster(STUDY, seed)
