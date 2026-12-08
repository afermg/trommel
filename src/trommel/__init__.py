"""Reference-aware processing of morphological profiles."""

from .pipeline import Pipeline, Reference
from .steps import Estimator, FrozenINT, JointStep, LocalStep, PlateMAD, SelectFeatures

__version__ = "0.2.0"
__all__ = [
    "Estimator",
    "FrozenINT",
    "JointStep",
    "LocalStep",
    "Pipeline",
    "PlateMAD",
    "Reference",
    "SelectFeatures",
]
