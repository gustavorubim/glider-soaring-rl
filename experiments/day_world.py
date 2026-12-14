"""Matched declaration choices, forecast ensembles and physically audited flight tests."""

import csv
import hashlib
import math
import os
from datetime import datetime
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch
from cockpit_train import PACKAGE, CockpitPanel, frozen, study
from pilot_inputs import base
from pilot_panel import PilotPanel
from predict_eval import action

from soaring_rl.envs.clouds import cloud_map
from soaring_rl.envs.realism import Background, RealisticSoaringEnv
from soaring_rl.envs.task_generator import TaskDistribution, build_task

OUT = study.ROOT / "experiments/results/daystudy"
REPORT = study.ROOT / "docs/day-study"
RUN = os.environ.get("SOARING_DAY_RUN")
if RUN:
    if not RUN.isalnum():
        raise ValueError("Use an alphanumeric run name")
    OUT = OUT / RUN
    REPORT = OUT / "report"
OFFERS = {"development": (311000000, 6), "validation": (312000000, 8), "test": (313000000, 12)}
CHOICES = ((18, 60), (18, 33), (19, 60), (19, 33))


@lru_cache(None)
def archive():
    data = {}
    with (REPORT / "forecast.csv").open() as stream:
        for r in csv.DictReader(stream):
            day = r["utc"][:10]
            assert (
                float(r["forecast_issue_unix"])
                < datetime.fromisoformat(day + "T18:00:00+00:00").timestamp()
            )
            data.setdefault(r["split"], {}).setdefault(day, {})[int(r["utc"][11:13])] = tuple(
                float(r[k]) for k in ("wind_e", "wind_n", "pbl_m", "cloud_pct", "heat_w_m2")
            )
    return data


def offers(split):
    offset, n = OFFERS[split]
    for i, day in enumerate(archive()[split]):
        for j in range(n):
            for h, d in CHOICES:
                yield (split, day, offset + 100 * i + j, h, d)


def forecast(case):
    split, day, seed, h, _ = case
    u, v, z, c, q = archive()[split][day][h]
    # Paired forecast anomalies for both time slots. No outcomes or realized conditions.
    a, b, k, w = np.random.default_rng([seed, 511]).standard_normal(4)
    return np.array(
        [
            u + a,
            v + b,
            np.clip(z * math.exp(0.18 * k), 550, 2600),
            np.clip(c / 100 + 0.16 * w, 0, 1),
            np.clip(q * math.exp(0.15 * k - 0.12 * w), 80, 680),
        ]
    )


def weather(case):
    u, v, z, c, q = forecast(case)
    a, b, k, w, j = np.random.default_rng([case[2], 512]).standard_normal(5)
    z = float(np.clip(z * math.exp(0.10 * k), 500, 2900))
    bg = Background(
        at_750=(u + 0.65 * a, v + 0.65 * b),
        depth_m=z,
        cloud_fraction=float(np.clip(c + 0.12 * w, 0, 1)),
        heat_w_m2=q * math.exp(0.09 * k - 0.08 * w),
        strength_scale=2.0,
    )
    # Occupancy proxy held roughly constant across depths, larger cores farther apart.
    radius = float(np.clip(0.27 * z * math.exp(0.075 * j), 215, 550))
    return bg, radius, 0.30 * (450 / radius) ** 2


def shape(case):
    return (1, 2, 3)[case[2] % 3]


class Day(RealisticSoaringEnv):
    def __init__(self, case, variant="standard"):
        self.case, self.variant = case, variant
        bg, radius, density = weather(case)
        distribution = TaskDistribution(
            n_turnpoints=(shape(case),),
            total_km=(60, 60),
            thermal_density=(density, density),
            thermal_radius=(radius, radius),
            time_limit_s=((21 - case[3]) * 3600,) * 2,
        )
        super().__init__(background=bg, task_sampler=distribution, energy_exchange=True)

    def reset(self, **kw):
        super().reset(**kw)
        # Always sample the same outer domain first, then shorten the declaration.
        scale = self.case[4] / 60
        pts = [(p.x * scale, p.y * scale) for p in self.task.waypoints[1:-1]]
        self.task = build_task(pts)
        self.task_meta.update(total_km=self.case[4], max_time=self.max_time)
        self._cached_nav_info = None
        s = self.state
        self._prev_dist_to_wp = self.task.get_nav_info(s.x, s.y)["dist_to_wp"]
        self._prev_remaining_distance = self.task.remaining_distance
        self._prev_potential = self._potential(self.task.distance_to_go(s.x, s.y))
        if self.variant == "spread":
            # Width sensitivity with identical integrated plume flux and compensating sink.
            f = self.thermals
            f._thermal_radius *= 1.3
            f.integrals *= 1.3**2
            f.peak /= 1.3**2
            f.update(0)
        return self._get_observation(), self._get_info()


@lru_cache(1)
def parent():
    return frozen(PACKAGE)[0]


class Motor:
    def __init__(self):
        self.x = np.zeros((1, 704), np.float32)
        self.net = parent()

    @torch.no_grad()
    def read(self, frame, oracle=None):
        self.x[:, :-88] = self.x[:, 88:].copy()
        self.x[0, -88:-25] = base(frame)
        if oracle is not None:
            # Perfect knowledge of the moving cores at our height, 90 s into the future.
            e = oracle
            f, s = e.thermals, e.state
            tx, ty = f.tilt(s.alt)
            u, v = e.wind.get_wind_at_altitude(1000)
            cues = SimpleNamespace(
                x=f._thermal_x + tx + 90 * u,
                y=f._thermal_y + ty + 90 * v,
                s=f.peak
                * f.pulse(e.time + 90)
                * np.clip((1 - s.alt / f._thermal_top_alt) / 0.6, 0, 1),
            )
            self.x[0, -74:-25] = cloud_map(cues, *e.field_xy(s.x, s.y), s.heading, f.bounds)
        self.x[0, -88:].clip(-10, 10, out=self.x[0, -88:])
        return action(self.net, self.x)[0]


def identity(e):
    f = e.thermals
    h = hashlib.sha256(repr((e.background, f.bounds, f.wave, e.glider.MASS, e.state.alt)).encode())
    for v in (
        *e.wind.measured_wind,
        e.wind.phase,
        e.wind.weights,
        f._thermal_x,
        f._thermal_y,
        f._thermal_radius,
        f.peak,
        f.duty,
        f.initial_phase,
        f.period_s,
        f._thermal_top_alt,
        e.cues.s,
    ):
        h.update(np.asarray(v, dtype="<f8").tobytes())
    return h.hexdigest()


def diagnostics(trace):
    # Maximal encounters of >=5s of actual net atmospheric lift >1 m/s,
    # coalescing short gaps; use only encounters with a full follow-up window.
    t = np.array(trace)
    active = np.flatnonzero(t[:, 3] > 1.0)
    counts = dict(encounters=0, missed=0, no_gain=0, gained=0, low_exits=0)
    for a in np.split(active, np.flatnonzero(np.diff(active) > 10) + 1):
        if len(a) < 5 or a[0] + 90 >= len(t):
            continue
        x = t[a[0] : a[0] + 91]
        counts["encounters"] += 1
        if (np.abs(x[:45, 4]) > 0.35).sum() < 12:
            counts["missed"] += 1
        elif x[-1, 2] - x[0, 2] < 30:
            counts["no_gain"] += 1
        else:
            counts["gained"] += 1
        if t[a[-1], 2] < 300 and a[-1] + 10 < len(t):
            counts["low_exits"] += 1
    return counts


@torch.inference_mode()
def fly(job):
    case, arm, s = job
    split, day, seed, h, d = case
    e = Day(case, arm)
    learned = arm not in ("auto", "oracle", "spread")
    if learned:
        from day_train import decision

        decide = decision(arm, s, case)
    panel = CockpitPanel(e, "visual") if learned else PilotPanel(e, groups=())
    flight = study.AuditedFlight(panel, zero_reward=True)
    obs, _ = flight.reset(seed=seed)
    sky = identity(e)
    motor = Motor()
    trace = []
    while True:
        cmd = motor.read(panel.frame, e if arm == "oracle" else None)
        if learned:
            cmd = decide(obs, cmd, panel.frame.panel.tick)
        obs, _, term, trunc, info = flight.step(cmd)
        p = e.state
        trace.append((p.x, p.y, p.alt, e._current_thermal_lift, p.bank))
        if term or trunc:
            break
    r = info["audit"]
    assert r["energy_error"] < 1e-6 and abs(r["km"] - d) < 1e-5
    key = f"{seed}-{h}-{d}-{arm}-{s}"
    np.savez_compressed(OUT / (key + ".npz"), trace=np.float32(trace[::5]), route=flight.waypoints)
    flight.close()
    return dict(
        split=split,
        day=day,
        seed=seed,
        hour=h,
        distance=d,
        condition=f"{h}-{d}",
        arm=arm,
        train_seed=s,
        sky=sky,
        finish=int(r["outcome"] == "finished"),
        last_leg=int(r["points"] == r["n_points"] - 1),
        **diagnostics(trace),
        **r,
    )
