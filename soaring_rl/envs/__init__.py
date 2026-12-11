"""Gymnasium environment for cross-country soaring simulation."""

from .glider_dynamics import GliderDynamics, GliderState
from .soaring_env import CurriculumSoaringEnv, SoaringEnv
from .task import TriangleTask, Waypoint
from .thermal_model import Thermal, ThermalField
from .wind_model import WindModel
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
