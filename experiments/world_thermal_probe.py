"""Probe the current instrument with the same along-track headwind change at different headings."""

import json

import numpy as np
from world_thermal_weather import DOCS

from soaring_rl.world import air
from soaring_rl.world import flight as f
from soaring_rl.world.gliders import density, polar


def instrument(deg, lag, headwind):
    psi = np.radians(deg)
    area, mass, cd0, k, vne, clmax = polar(0)
    s = np.zeros(f.NS)
    p = np.zeros(f.NP)
    sk = np.zeros(len(air.SKY))
    sk[air.CELL], sk[air.PERIOD] = 1000, 1000
    for key, val in dict(
        area=area,
        mass=mass,
        d_mass=mass,
        cd0=cd0,
        d_cd0=cd0,
        k=k,
        d_k=k,
        clmax=clmax,
        vne=vne,
        drag=1,
        roll=0.4,
        lag=lag,
        ias_bias=1,
    ).items():
        p[f.Q[key]] = val
    # No new random noise. In second(), the initial horizontal gust is multiplied by .85.
    # Its previous sensor sample is zero. The identical still-air run removes aerodynamic sink.
    s[f.S_GU] = -headwind * np.sin(psi) / 0.85
    s[f.S_GV] = -headwind * np.cos(psi) / 0.85
    s[f.S_H] = s[f.S_GH] = 900
    s[f.S_TOP], s[f.S_V], s[f.S_PSI] = 1600.0, 30.0, psi
    s[f.S_P00] = s[f.S_P11] = 1
    cmd = np.array([0.0, 30 * np.sqrt(density(900) / 1.225)])
    f.second(
        s,
        p,
        sk,
        np.zeros((1, 2, 2, 2, 2), np.int16),
        np.ones((1, 5)),
        np.zeros((f.CLIMBS, f.NC)),
        np.array([88172645463325252], np.uint64),
        0,
        cmd,
    )
    return s[f.S_TE]


if __name__ == "__main__":
    response = {
        lag: {
            deg: round(instrument(deg, lag, 1.0) - instrument(deg, lag, 0.0), 6)
            for deg in range(0, 360, 45)
        }
        for lag in (1, 2, 3)
    }
    print(response)
    (DOCS / "probe.json").write_text(json.dumps(response, indent=1) + "\n")
