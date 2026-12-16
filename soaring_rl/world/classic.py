"""The conventional pilot: MacCready speeds, thermal centring and a safe final glide.

It sees exactly the same inputs as the learned pilots and shares their autopilot. Its thresholds
were tuned by random search on training days (experiments/world_classic.py).
"""

import numpy as np

from . import cockpit
from . import flight as f

I = {n: i for i, n in enumerate(cockpit.NAMES)}  # noqa: E741
# The teacher every pilot imitated first. The benchmark uses the later tuning in docs/world/classic.json.
TUNED = dict(mc_scale=0.371, mc_min=0.900, enter=1.018, leave=0.878, low=0.600, top=0.960, detour=0.391, spread=1.230, margin=0.256, bank=0.520, search=2.000)


def classic(obs, p=None, use_map=True):
    """Plans for a batch of flights: kind and (heading offset, MacCready, bank, shift, shift)."""
    p = {**TUNED, **(p or {})}

    def g(n):
        return obs[:, I[n]].astype(float)

    frac = np.clip(g("height_frac"), 0, 1.2)
    agl = g("agl") * 1000
    top = g("top") * 2000
    expect = np.maximum(0.1, 0.62 * g("wst") * 3 * np.sqrt(np.clip(top / 1200, 0.2, 1)) - 0.35)
    seen = g("best_climb") * 3
    have = g("n_climb") > 0
    mc = p["mc_scale"] * np.where(have & (seen > 0), 0.5 * (seen + expect), expect)
    # Fly carefully when low.
    care = np.clip((frac - p["low"]) / 0.4, 0.0, 1.0)
    mc = np.maximum(p["mc_min"] * care, mc * care)
    home = np.where(mc > 1, g("margin2"), g("margin1"))
    circling = (g("is_left") + g("is_right")) > 0.5
    t = g("mode_time") * 300
    want = np.maximum(0.15, mc * p["enter"] * (0.4 + 0.6 * care))
    climb_here = g("net10") * 3 - 0.95
    start = ~circling & (climb_here > want) & (frac < 0.85) & (home < p["margin"]) & (agl > 230)
    avg = g("turn_avg") * 3
    enough = (frac > p["top"]) | (home > p["margin"] + 0.05)
    poor = (t > 75) & (avg < np.maximum(0.1, p["leave"] * mc))
    failed = (t > 35) & (avg < 0.0) & (g("te30") * 3 < 0.2)
    leave = circling & (enough | poor | failed)
    kind = np.full(len(obs), f.CRUISE)
    stay = circling & ~leave
    kind[stay] = np.where(g("is_left") > 0.5, f.LEFT, f.RIGHT)[stay]
    # Turn towards the better side of the map, or the side of the last heading error.
    side = np.where(g("wp_sin") > 0, f.RIGHT, f.LEFT)
    kind[start] = side[start]
    head = np.zeros(len(obs))
    if use_map:
        rays = obs[:, I["lift_0_0"] : I["lift_0_0"] + 96].reshape(-1, 6, 16)
        near = 0.45 * rays[:, 1] + 0.35 * rays[:, 2] + 0.2 * rays[:, 3]
        a = np.arange(16) * 2 * np.pi / 16
        a = (a + np.pi) % (2 * np.pi) - np.pi
        need = 1.0 + p["search"] * 2 * (1 - care)
        score = p["detour"] * need[:, None] * near - (1 - np.cos(a)) * 1.0
        score[:, np.abs(a) > p["spread"] + 0.6] = -1e9
        score[:, 0] += 0.02
        head = a[score.argmax(1)]
        head = np.where(home > p["margin"], 0.0, head)
    act = np.zeros((len(obs), 5))
    act[:, 0], act[:, 1], act[:, 2] = head, np.minimum(mc, 4.0), p["bank"]
    divert = (g("field0_arrive") < np.tanh((90 - 250) / 400)) & (agl < 600) & ~(stay & (avg > 0.2)) & (home < 0)
    kind[divert] = f.LAND
    return kind, act
