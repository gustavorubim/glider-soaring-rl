"""Measured wind components for the Florida-sounding study."""

import json
import math
from functools import lru_cache
from importlib.resources import files

import numpy as np


@lru_cache(maxsize=1)
def catalogue():
    payload = json.loads(
        files("soaring_rl.envs").joinpath("data/tampa-winds-2026.json").read_text()
    )
    bins = np.asarray(payload["agl_m"], dtype=float)
    groups = {k: [] for k in ("train", "development", "transfer")}
    for day, profile in sorted(payload["profiles"].items()):
        uv = np.asarray(profile["uv_mps"], dtype=float)
        uv.flags.writeable = False
        groups[profile["split"]].append((day, uv))
    bins.flags.writeable = False
    return bins, groups


def apply_sounding(wind, name, seed, th_seed):
    heights, groups = catalogue()
    split = (
        "transfer"
        if name in ("sonde_test", "sonde_log_test")
        else "development"
        if name in ("sonde_dev", "sonde_log_dev")
        else "train"
    )
    options = groups[split]
    rng = np.random.default_rng([th_seed, 47621])
    # The transfer panel enumerates launch dates; training draws a date with its own RNG.
    idx = (
        (int(seed) % 1000) % len(options)
        if split != "train" and seed is not None
        else int(rng.integers(len(options)))
    )
    day, uv = options[idx]
    u, v = uv[heights == 1000][0]
    factor = min(3.0, max(0.5, math.log(1000.0 / wind.SURFACE_ROUGHNESS) / wind._LOG_REF))
    wind.mean_speed = float(math.hypot(u, v) / factor)
    wind.mean_direction = math.atan2(-u, -v)
    wind.sounding_day = day
    # The log control shares the wind vector at 1,000 m and gust intensity.
    if name not in ("sonde_log_test", "sonde_log_dev", "sonde_log_mix"):
        wind.measured_wind = (heights, uv[:, 0], uv[:, 1])
    return day
