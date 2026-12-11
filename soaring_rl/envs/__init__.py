"""Gymnasium environment for cross-country soaring simulation."""

from .soaring_env import SoaringEnv, CurriculumSoaringEnv
from .glider_dynamics import GliderDynamics, GliderState
from .thermal_model import ThermalField, Thermal
from .wind_model import WindModel
from .task import TriangleTask, Waypoint
from .wrappers import EgocentricObservationWrapper, NormalizedObservationWrapper, load_normalizer

__all__ = [
    "SoaringEnv",
    "CurriculumSoaringEnv",
    "GliderDynamics",
    "GliderState",
    "ThermalField",
    "Thermal",
    "WindModel",
    "TriangleTask",
    "Waypoint",
    "NormalizedObservationWrapper",
    "EgocentricObservationWrapper",
    "load_normalizer",
]
