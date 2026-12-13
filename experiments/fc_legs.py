"""D. Counterfactual straight legs using a common polar, arrival gate and climb draws."""

from itertools import product

import numpy as np
import pandas as pd
from fc_train import REPORT

from soaring_rl.envs.glider_dynamics import GliderDynamics


def integrate(glider, v, distance, along, cross, drag):
    # Each leg starts at 24 m/s. Include bank sink through rollout and kinetic height.
    t = loss = 0.0
    for i in range(14):
        speed = min(v, 24 + 0.8 * (i + 1))
        bank = np.deg2rad(max(0, 24 - 6 * i))
        if abs(cross) >= speed:
            return np.inf, np.inf
        ground = np.sqrt(speed**2 - cross**2) + along
        if ground <= 0:
            return np.inf, np.inf
        dt = min(1, distance / ground) if i < 13 else distance / ground
        t += dt
        loss += dt * glider.get_sink_rate(speed, bank) * drag
        distance -= dt * ground
        if distance <= 0:
            break
    return t, loss + (speed**2 - 24**2) / 19.62


def simulate():
    glider = GliderDynamics()
    rng = np.random.default_rng(117110000)
    speeds = np.arange(24, 35, 2)
    rows = []
    for case, (height, distance, along, climb, cross, drag, bias) in enumerate(
        product(
            (650, 950, 1400),
            (7000, 14000, 22000),
            (-9, 0, 7),
            (0.5, 1.5, 3.0),
            (0, 7),
            (1, 1.12),
            (0, 3),
        )
    ):
        expected = np.clip(climb + rng.normal(0, 0.55), 0.25, 3)

        def table(w, c, factor):
            return np.array([integrate(glider, v, distance, w, c, factor) for v in speeds]).T

        clock, loss = table(along, cross, drag)
        t, h = table(along + bias, cross, 1.0)
        ts, hs = table(0, 0, 1.0)
        # Draw a common change in encounter distance and climb on weak days.
        weak = rng.normal(size=(192, 1))
        miss = rng.random((192, 1)) < 0.14
        k = np.clip(1 + 0.13 * weak + 0.35 * miss, 0.7, 1.7)
        rate = np.maximum(0.25, expected - 0.4 * weak - 0.45 * miss)
        risk = (h * k > height - 300).mean(axis=0)
        scores = dict(
            economy=h,
            still=ts + hs,
            fixed=t + h,
            rolling=t + h / expected,
            stochastic=((t + h / rate) * k).mean(axis=0) + 3600 * risk,
        )
        for name, score in scores.items():
            j = np.argmin(score)
            rows.append(
                dict(
                    case=case,
                    method=name,
                    degraded=drag > 1,
                    biased=bias > 0,
                    seconds=clock[j],
                    speed=speeds[j],
                    loss=loss[j],
                    reserve=height - loss[j] >= 300,
                    arrival_error=abs(h[j] - loss[j]),
                    cycle=clock[j] + loss[j] / climb,
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = simulate()
    summary = df.groupby(["degraded", "biased", "method"]).mean().drop(columns="case")
    summary.to_csv(REPORT / "legs.csv", float_format="%.5f")
    print(df.groupby("method").mean().round(2).to_string())
