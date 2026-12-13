"""C. One engagement rule and bank law with three simulated thermal estimators."""

import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import roll_study as study
from fc_train import OUT, REPORT, guides
from flight_drills import Encounter, measures
from lift_tracker import LiftTracker, circle_command

GRID = np.array(
    list(product(range(-150, 151, 30), range(-150, 151, 30), (60, 100, 150), (1.3, 2.6)))
)
OFFSET = GRID[:, 0] + 1j * GRID[:, 1]
METHODS = ("tracker", "sector", "posterior")


def estimate(history, kind, prior):
    xy, z = zip(*history, strict=True)
    points = np.array(xy[:-2])
    strength = np.maximum(0, np.array(z[2:]) - 0.25)
    if kind == "sector":
        # Eight azimuth sectors around the recent track centroid.
        center = points.mean()
        idx = np.floor((np.angle(points - center) + math.pi) * 4 / math.pi).astype(int) % 8
        den = np.bincount(idx, minlength=8)
        mean = np.bincount(idx, weights=strength, minlength=8) / np.maximum(1, den)
        use = idx == np.argmax(mean)
        return points[use].mean(), 0.0
    centers = prior + OFFSET
    cost = np.zeros(len(centers))
    for p, v in zip(points, strength, strict=True):
        model = GRID[:, 3] * np.exp(-((abs(p - centers) / GRID[:, 2]) ** 2))
        cost += (v - model) ** 2
    mass = np.exp(-(cost - cost.min()) / (2 * 0.55**2))
    mass /= mass.sum()
    candidate = centers @ mass
    sd = math.sqrt((abs(centers - candidate) ** 2) @ mass)
    return candidate, sd


class Alternative(LiftTracker):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.estimate = None
        self.sd = 0.0
        self.tick = 0

    def command(self, x, y, h, netto, wx, wy, base):
        p = complex(x, y) - self.wind
        cmd = super().command(x, y, h, netto, wx, wy, base)
        self.tick += 1
        if self.target is None or self.method == "tracker":
            self.estimate = self.target
            return cmd
        if self.estimate is None or self.tick % 4 == 0:
            point, self.sd = estimate(self.history, self.method, self.target)
            blend = 0.45 if self.sd < 90 else 0.1
            self.estimate = self.target + blend * (point - self.target)
        delta = self.estimate - p
        return circle_command(delta.real, delta.imag, h, self.direction, 46)


def run(job):
    seed, (weather, offset, wind, radius, power, lag) = job

    def sampler(rng):
        return dict(
            turnpoints=[(0.0, 35000.0)],
            thermal_density=1e-6,
            wind_speed=wind,
            thermal_radius=radius,
            max_time=10800.0,
            thermal_drift=True,
            lift_sensor="vario",
            wind_sensor="estimate",
        )

    _, cfg, mode = study.policy("completion")
    args = SimpleNamespace(
        **dict(cfg, level="night:ordinary", sky_profile="shifted", speed_guidance=mode)
    )
    vec = study.run.make_vec(args, 1, None)
    guide = next(guides(vec))
    e = guide.unwrapped
    e.task_sampler = sampler
    fixture = Encounter(guide.env)
    fixture.radius, fixture.offset, fixture.height = radius, offset, 800
    guide.env = fixture
    rows = []
    for method in METHODS:
        vec.seed(seed)
        vec.reset()
        trackers = {k: Alternative(k) for k in METHODS}
        e._climb_lag = lag
        e._mean_strength[:] = 0 if weather == "blank" else power
        e._age_thermals(0)
        core = e.thermals.get_lift
        if weather == "twin":
            e.thermals.get_lift = lambda x, y, h: core(x, y, h) + 0.85 * core(x - 180, y - 95, h)
        data = []
        errors = {k: [] for k in METHODS}
        for t in range(150):
            if t == 65 and weather == "fade":
                e._mean_strength[:] = 0
            if weather == "shear":
                e.thermals._thermal_x[0] = offset + 1.5 * t
            s = e.state
            wx, wy = e.sensed_wind(s.alt)
            base = np.array([0.0, 0.0], dtype="f")
            true = e.thermals._thermal_x[0] + 250j + complex(*e._drift_off)
            for name, tracker in trackers.items():
                if method != "tracker" and method != name:
                    continue
                drift = tracker.wind
                action = tracker.command(s.x, s.y, s.heading, e.sensed_lift, wx, wy, base)
                if name == method:
                    command = action
                if (
                    tracker.estimate is not None
                    and weather != "blank"
                    and (weather != "fade" or t < 65)
                ):
                    errors[name].append(abs(tracker.estimate + drift - true))
            _, _, done, _ = vec.step(command[None])
            assert not done[0] and not guide.final_active
            s = e.state
            data.append(
                (
                    s.x,
                    s.y,
                    s.alt,
                    s.airspeed,
                    s.heading,
                    math.degrees(s.bank),
                    0,
                    true.real,
                    true.imag,
                    e.sensed_lift,
                    int(trackers[method].target is not None),
                )
            )
        if weather == "twin":
            e.thermals.get_lift = core
        fields = "x y alt speed heading bank guided core_x core_y netto engaged".split()
        track = dict(zip(fields, np.asarray(data).T, strict=True))
        np.savez(OUT / "cores" / f"{seed}-{method}.npz", **track)
        row = measures(track, 800)
        row.update(
            seed=seed,
            weather=weather,
            method=method,
            offset=offset,
            wind=wind,
            radius=radius,
            power=power,
            lag=lag,
            engaged=int(track["engaged"].any()),
            starts=trackers[method].starts,
            reacquire=max(0, trackers[method].starts - 1),
            active_end=track["engaged"][-30:].sum(),
        )
        if method == "tracker":
            for key, values in errors.items():
                row["error_" + key] = np.mean(values) if values else np.nan
        rows.append(row)
    vec.close()
    return rows


if __name__ == "__main__":
    (OUT / "cores").mkdir(exist_ok=True, parents=True)
    cases = product(
        ("normal", "blank", "twin", "fade", "shear"),
        (-90, 0, 90),
        (0, 7),
        (85, 145),
        (1.7, 2.7),
        (2, 5),
    )
    with ProcessPoolExecutor(max_workers=3, initializer=study.B.one_thread) as pool:
        rows = [r for block in pool.map(run, enumerate(cases, 116110000)) for r in block]
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "centering.csv", index=False, float_format="%.6f")
    print(
        df.groupby(["weather", "method"])[["capture", "energy120", "engaged", "reacquire"]]
        .mean()
        .round(2)
    )
