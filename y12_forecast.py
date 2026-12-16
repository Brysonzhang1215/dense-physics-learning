"""Forecast 50 frames of the 71 retained channels in original XYZ order."""

from million_forecast import load_forecaster
from y12_study import STUDY


def forecaster(seed=42):
    """Input shape (30, 71) or (batch, 30, 71), with original column 34 omitted."""
    return load_forecaster(STUDY, seed)
