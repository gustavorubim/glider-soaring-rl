"""Paired closed-loop A, D and F. Changes are confined to experimental wrappers."""

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache, partial
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd
import roll_study as study
from fc_instruments import MASKS, Cockpit, mc
from fc_train import OUT, REPORT, SEEDS, Planner
from flight_eval import PANELS
from roll_analysis import examine
from stable_baselines3 import PPO

from soaring_rl.envs.speed_guidance import SpeedGuidance

SENSORS = ["clean", "dark", "panel", "panel_dark", "late", "late_dark"]
SPEED = ["still", "fixed", "rolling", "cautious"]


class Feed(gym.ObservationWrapper):
    """Replace sampled fields across the network, guidance and planner at once."""

    def __init__(self, env, arm):
        super().__init__(env)
        self.arm = arm
        self.guide = env.env
        self.guide.action = self.guidance

    def reset(self, **kwargs):
        self.rng = np.random.default_rng(kwargs.get("seed"))
        self.pending = self.last = None
        self.tick = 0
        return super().reset(**kwargs)

    def guidance(self, cmd):
        g = self.guide
        v = SimpleNamespace(
            unwrapped=g.reading,
            mode=g.mode,
            reserve_alt=g.reserve_alt,
            final_active=g.final_active,
            cruise_active=g.cruise_active,
            legs=g.legs,
            speeds=g.speeds,
            track_command=SpeedGuidance.track_command,
        )
        out = SpeedGuidance.action(v, cmd)
        g.final_active, g.cruise_active = v.final_active, v.cruise_active
        return out

    def observation(self, obs):
        if "dark" in self.arm:
            obs[14:] = 0
        e = self.unwrapped
        if self.arm == "dark":
            self.guide.reading = e
            return obs
        s = e.state
        dx, dy, dh, dv, db, dr = self.rng.standard_normal(6)
        state = SimpleNamespace(
            x=s.x + 3 * dx,
            y=s.y + 3 * dy,
            heading=s.heading + 0.035 * dh,
            bank=s.bank + 0.018 * db,
            airspeed=s.airspeed + 0.35 * dv,
            yaw_rate=s.yaw_rate + 0.009 * dr,
            alt=e.pilot_altitude,
        )
        wind = e.sensed_wind(s.alt)
        packet = (state, wind, e.sensed_lift, e.pilot_climb, self.tick)
        if "late" in self.arm:
            sample = self.pending or packet
            self.pending = packet
            if self.last and 25 <= self.tick % 90 < 30:
                sample = self.last
        else:
            sample = packet
        self.tick += 1
        self.last = sample
        s, wind, netto, gross, stamp = sample
        self.guide.reading = SimpleNamespace(
            state=s,
            task=e.task,
            glider=e.glider,
            pilot_altitude=s.alt,
            pilot_climb=gross,
            sensed_lift=netto,
            sensed_wind=lambda h: wind,
            stamp=stamp,
        )
        nav = e.task.get_nav_info(s.x, s.y)
        b = nav["bearing_to_wp"]
        obs[:10] = (
            math.sin(b - s.heading),
            math.cos(b - s.heading),
            min(10, nav["dist_to_wp"] / 1e4),
            e.task.distance_to_go(s.x, s.y) / max(1, e.task.total_distance),
            (s.alt - e.min_altitude) / 1000,
            gross / 3,
            netto / 3,
            s.airspeed / 30 - 1,
            s.bank / math.radians(60),
            s.yaw_rate / 0.3,
        )
        r = s.heading if self.env.wind_frame == "heading" else b
        wx, wy = wind
        obs[12:14] = (
            (wx * math.sin(r) + wy * math.cos(r)) / 10,
            (wx * math.cos(r) - wy * math.sin(r)) / 10,
        )
        return obs


class Trial(Planner):
    def __init__(self, guide, arm):
        super().__init__(guide, "route")
        self.test = arm
        self.reading = None

    @property
    def unwrapped(self):
        if self.reading is not None:
            return self.reading
        return self.env.unwrapped

    def reset(self, **kwargs):
        self.climb = 1.0
        self.target = 0
        self.uses = 0
        return super().reset(**kwargs)

    def apply(self, cmd, guided):
        self.reading = getattr(self.guide, "reading", None)
        try:
            out = super().apply(cmd, guided)
        finally:
            self.reading = None
        if self.test not in SPEED:
            return out
        e = self.unwrapped
        s = e.state
        if abs(s.bank) > 0.4 and e.pilot_climb > 0.2:
            self.climb += 0.025 * (min(e.pilot_climb, 4) - self.climb)
        if (
            self.log[-1][0]
            or abs(s.bank) > 0.25
            or abs(out[0]) > 0.23
            or e.pilot_altitude < 650
            or not e.task.started
        ):
            self.target = 0
            return out
        if not self.target or len(self.log) % 10 == 0:
            wx, wy = e.sensed_wind(s.alt)
            sh, ch = math.sin(s.heading), math.cos(s.heading)
            a, c = wx * sh + wy * ch, wx * ch - wy * sh
            if self.test == "still":
                a = c = 0
            rate = 1 if self.test in ("still", "fixed") else self.climb
            if self.test == "cautious":
                rate *= min(0.85, (e.pilot_altitude - 450) / 1100)
            self.target = mc(self.guide.speeds, a, c, rate)
        if self.target:
            out = out.copy()
            out[1] = (self.target - 24) / 10
            self.uses += 1
        return out

    def extra_trace(self):
        return dict(**super().extra_trace(), uses=self.uses)


@lru_cache
def load(name):
    model, cfg, mode = study.policy("completion")
    if name in SENSORS[1:]:
        cfg = dict(cfg, instrument_wrapper=partial(Feed, arm=name))
    elif "-" in name:
        model = PPO.load(OUT / name / "model.zip", device="cpu")
        cfg = dict(cfg, instrument_wrapper=partial(Cockpit, group=name.split("-")[1]))
    return model, cfg, mode


def worker(stage, panel, case, variant):
    family, seed, n = case
    path = OUT / stage
    name = variant if "-" in variant or variant in SENSORS[1:] else "completion"
    arm = "route" if "-" in variant or variant == "clean" else variant
    dest = path / f"{seed}-{name}-{arm}.npz"
    if not dest.exists():
        study.flight((*case, name, arm, path, False), Trial, panel, PANELS[panel][1], load)
    with np.load(dest) as z:
        row, _ = examine(z)
        row.update(
            uses=int(z["uses"]),
            variant=variant,
            panel=panel,
            changes=int((abs(np.diff(z["trace"][:, 13])) > 2).sum()),
        )
    return row


def design(stage, finalists):
    if stage == "screen":
        return 110110000, 1, ["clean"] + [f"{s}-{g}" for s in SEEDS[:3] for g in MASKS]
    if stage == "hardware":
        return 112110000, 3, SENSORS + SPEED
    if stage == "confirm":
        return 114110000, 10, ["clean"] + finalists
    raise ValueError(stage)


def run(stage, finalists, workers=20):
    base, count, variants = design(stage, finalists)
    (OUT / stage).mkdir(exist_ok=True, parents=True)
    jobs = [
        (stage, p, case, a)
        for i, p in enumerate(PANELS)
        for case in study.launches(base + i * 1000000, count, PANELS[p][1])
        for a in variants
    ]
    rows = []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for f in as_completed([pool.submit(worker, *j) for j in jobs]):
            rows.append(f.result())
            if len(rows) % 40 == 0:
                print(stage, len(rows), len(jobs), round(time.monotonic() - start), flush=True)
    df = pd.DataFrame(rows).sort_values(["seed", "variant"])
    assert df.groupby("seed").fingerprint.nunique().max() == 1
    df.to_csv(REPORT / f"{stage}.csv", index=False, float_format="%.9g")
    print(df.groupby("variant")[["finish", "safe", "score_time"]].mean(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
