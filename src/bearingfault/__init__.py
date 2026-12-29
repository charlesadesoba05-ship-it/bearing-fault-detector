"""Bearing fault detection from vibration: envelope analysis + scikit-learn."""

from .bearings import CWRU_DRIVE_END, BearingGeometry
from .features import FEATURE_NAMES, envelope_spectrum, extract_features
from .model import build_dataset, evaluate, make_model, train

__version__ = "1.0.0"

__all__ = [
    "BearingGeometry",
    "CWRU_DRIVE_END",
    "FEATURE_NAMES",
    "build_dataset",
    "envelope_spectrum",
    "evaluate",
    "extract_features",
    "make_model",
    "train",
]
