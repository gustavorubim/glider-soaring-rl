"""Inference utilities for thermal prediction."""

__all__ = [
    "ThermalPredictor",
]

# Lazy imports
def __getattr__(name):
    if name == "ThermalPredictor":
        from .predictor import ThermalPredictor
        return ThermalPredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
