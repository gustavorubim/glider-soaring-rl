"""Glider polars. A parabolic drag polar fitted to published best glide, with density and load effects."""

import math

import numpy as np
from numba import njit

G = 9.81
RHO0 = 1.225
J = dict(cache=True, fastmath=True, error_model="numpy")
# name: wing area m2, mass kg, best L/D, at km/h, never-exceed km/h, max lift coefficient, max ballast kg
GLIDERS = {
    "ASK-21": (17.95, 500.0, 34.0, 90.0, 280.0, 1.40, 0.0),
    "LS4": (10.50, 361.0, 40.5, 98.0, 270.0, 1.45, 100.0),
    "LS8-15": (10.50, 370.0, 43.0, 103.0, 280.0, 1.45, 150.0),
    "ASG 29-18": (10.50, 450.0, 52.0, 112.0, 270.0, 1.45, 150.0),
    "Duo Discus": (16.40, 650.0, 45.0, 108.0, 263.0, 1.45, 0.0),  # never used in training
}
TRAINING = (0, 1, 2, 3)
NAMES = tuple(GLIDERS)


def polar(index, ballast=0.0):
    """Wing area, mass, zero-lift drag, induced drag factor, Vne (m/s), CLmax."""
    s, m, ld, v, vne, clmax, _ = GLIDERS[NAMES[index]]
    v = v / 3.6
    cl = 2 * m * G / (RHO0 * s * v * v)
    return s, m + ballast, cl / (2 * ld), 1.0 / (2 * ld * cl), vne / 3.6, clmax


@njit(inline="always", **J)
def density(h):
    return RHO0 * math.exp(-h / 9200.0)


@njit(inline="always", **J)
def coefficients(s, m, cd0, k, rho):
    """Sink = a V^3 + b n^2 / V at true airspeed V and load factor n."""
    return rho * s * cd0 / (2 * m * G), 2 * k * m * G / (rho * s)


@njit(inline="always", **J)
def sink(a, b, v, n=1.0):
    return a * v * v * v + b * n * n / v


@njit(inline="always", **J)
def best_glide(a, b):
    return (b / a) ** 0.25


@njit(inline="always", **J)
def speed_to_fly(a, b, mc, vmin, vmax):
    """MacCready speed for an expected climb, less any lift and plus any sink being flown through."""
    v = max((b / a) ** 0.25, (max(mc, 0.0) / (2 * a)) ** (1 / 3))
    for _ in range(5):
        f = 2 * a * v * v * v - 2 * b / v - mc
        v -= f / (6 * a * v * v + 2 * b / (v * v))
        v = max(v, 8.0)
    return min(max(v, vmin), vmax)


@njit(inline="always", **J)
def stall(s, m, clmax, rho, n=1.0):
    return math.sqrt(2 * m * G * n / (rho * s * clmax))


def summary():
    for i, name in enumerate(NAMES):
        s, m, c, k, vne, cl = polar(i)
        a, b = coefficients(s, m, c, k, RHO0)
        v = np.linspace(17, 60, 500)
        w = a * v**3 + b / v
        print(f"{name:11s} L/D {np.max(v / w):4.1f} at {v[np.argmax(v / w)] * 3.6:4.0f} km/h, "
              f"min sink {w.min():.2f} at {v[w.argmin()] * 3.6:3.0f}, sink at 160 km/h {np.interp(160 / 3.6, v, w):.2f}")


if __name__ == "__main__":
    summary()
