"""Isolate an unmarked thermal encounter and timed disappearance. No scores for task completion."""

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import roll_study as study
from overnight.audit import fingerprint
from phase_bank import PhaseControl
from phase_study import ARMS, REPORT

from soaring_rl.envs.clouds import Cues
from soaring_rl.envs.speed_guidance import SpeedGuidance


class SingleCore(gym.Wrapper):
    def reset(self, **kwargs):
        _, info = super().reset(**kwargs)
        e = self.unwrapped
        s = e.state
        e.wind.mean_direction = math.pi / 2
        s.alt = e._baro = e._sensed_alt = 800.0
        s.x = s.y = s.heading = 0.0
        s.wind_x, s.wind_y = e.wind.get_wind_at_altitude(s.alt)
        s.vx, s.vy = s.wind_x, 25 + s.wind_y
        e._drift_height = 800.0
        t = e.thermals
        assert len(t._thermal_x) == 1
        t._thermal_x[:] = self.offset
        t._thermal_y[:] = 250.0
        t._thermal_radius[:] = self.radius
        t._thermal_top_alt[:] = 2200.0
        t._thermal_base_alt[:] = 300.0
        e._mean_strength[:] = 2.4
        e._phase[:] = e._frequency[:] = 0.0
        e._age_thermals(0)
        e.cues = Cues(np.empty(0), np.empty(0), np.empty(0), np.empty(0, bool))
        e._cached_nav_info = None
        e._prev_potential = e._potential(e.task.distance_to_go(0, 0))
        e._prev_height = s.alt - e.min_altitude
        return e._get_observation(), info

    def step(self, action):
        e = self.unwrapped
        if e.time == 120:
            e._mean_strength[:] = 0.0
        return super().step(action)


def sample(job):
    seed, radius, offset, wind = job

    # An out-and-return puts the first turnpoint well beyond direct gliding range.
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

    records = []
    fp = None
    for name, arm in product(study.AGENTS, ARMS):
        model, cfg, mode = study.policy(name)
        args = SimpleNamespace(
            **{
                **cfg,
                "level": "night:ordinary",
                "sky_profile": "shifted",
                "speed_guidance": mode,
                "mission_objective": "off",
            }
        )
        vec = study.run.make_vec(args, 1, None)
        base = study.run.base_env(vec)
        base.task_sampler = sampler
        raw = vec
        while hasattr(raw, "venv"):
            raw = raw.venv
        guide = raw.envs[0]
        while not isinstance(guide, SpeedGuidance):
            guide = guide.env
        fixture = SingleCore(guide.env)
        fixture.radius, fixture.offset = radius, offset
        guide.env = fixture
        log = PhaseControl(guide, arm)
        guide.env = log
        try:
            vec.seed(seed)
            obs = vec.reset()
            key = fingerprint(base)
            if fp is None:
                fp = key
            assert fp == key
            for _ in range(180):
                act, _ = model.predict(obs, deterministic=True)
                log.raw = act[0]
                obs, _, done, _ = vec.step(act)
                assert not done[0] and not guide.final_active
            s = dict(zip(study.FIELDS, np.array(log.rows).T, strict=True))
            assert not np.any(s["lift"][120:])
            energy = s["alt"] + s["speed"] ** 2 / (2 * 9.81)
            gain = energy[:120] - (800 + 25**2 / (2 * 9.81))
            heading = np.unwrap(s["heading"])
            # Require a sustained turn and a 30 m gain over entry at the same instant.
            yaw = np.abs(heading[29:120] - np.r_[0.0, heading[:90]])
            hits = np.flatnonzero((gain[29:] >= 30) & (yaw >= np.radians(270))) + 30
            aligned = (abs(np.angle(np.exp(1j * heading[120:]))) < np.radians(20)) & (
                abs(s["bank"][120:]) < 15
            )
            exits = np.flatnonzero(np.convolve(aligned.astype(int), np.ones(5), mode="valid") == 5)
            records.append(
                dict(
                    seed=seed,
                    radius=radius,
                    offset=offset,
                    wind=wind,
                    agent=name,
                    arm=arm,
                    fingerprint=key,
                    capture=int(len(hits) > 0),
                    capture_s=int(hits[0]) if len(hits) else None,
                    energy120=gain[-1],
                    peak_gain=gain.max(),
                    aligned_by_60=int(len(exits) > 0),
                    aligned_s=int(exits[0]) + 5 if len(exits) else None,
                    progress_after=s["y"][-1] - s["y"][119],
                )
            )
        finally:
            guide.env = fixture
            vec.close()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep", action="store_true", help="Pair all five radii on the same 40 approaches"
    )
    sweep = parser.parse_args().sweep
    widths = [100, 120, 140, 160, 180] if sweep else [100, 180]
    jobs = [
        (86110000 + (i % 40 if sweep else i), *case)
        for i, case in enumerate(product(widths, [-60, -30, 0, 30, 60], [0, 2] * 4))
    ]
    with ProcessPoolExecutor(max_workers=3, initializer=study.B.one_thread) as pool:
        rows = [r for group in pool.map(sample, jobs) for r in group]
    REPORT.mkdir(exist_ok=True, parents=True)
    file = "radius-sweep.csv" if sweep else "drills.csv"
    with (REPORT / file).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "paired drill flights")


if __name__ == "__main__":
    main()
