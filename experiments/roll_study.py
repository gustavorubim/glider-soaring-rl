"""Run a fixed, paired control screen. From the repo root, run python experiments/roll_study.py."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import benchmark as B  # noqa: E402
import run  # noqa: E402
from overnight.audit import AuditedFlight  # noqa: E402
from overnight.bench import replay  # noqa: E402
from profiles import profile  # noqa: E402

from soaring_rl.envs.speed_guidance import SpeedGuidance  # noqa: E402

LEVELS = dict(
    ordinary="night:ordinary",
    sparse="night:sparse",
    wind="night:wind",
    narrow="test:width_100m",
    many="night:many",
    combined="night:combined",
)
AGENTS = ("completion", "cruise")
ARMS = ("original", "filter", "hold")
BASE = 83_110_000
OUT = ROOT / "experiments/results/roll-screen"
FIELDS = (
    "x y alt bank speed heading climb lift waypoint guided requested_bank requested_speed "
    "bank_target speed_target indicated_alt indicated_climb netto wx wy air_lift drift_x drift_y "
    "waypoint_distance remaining arrival_est"
).split()


def launches(base=BASE, count=20, levels=LEVELS):
    # Interleave families and select geometry using only the task sampler before any flight.
    groups = []
    for k, (family, level) in enumerate(levels.items()):
        sample = run.level_cfg(level)["task_sampler"]
        seed = base + 10000 * k
        group = []
        for j in range(count):
            n = (3 if family == "many" else 1) + (j + k) % 3
            while True:
                cfg = sample(np.random.default_rng(seed))
                seed += 1
                if len(cfg["turnpoints"]) == n:
                    break
            group.append((family, seed - 1, n))
        groups.append(group)
    return [case for block in zip(*groups) for case in block]


class Control(gym.Wrapper):
    """Inserted inside SpeedGuidance so guidance takes priority on every step."""

    def __init__(self, guide, arm):
        super().__init__(guide.env)
        self.guide, self.arm = guide, arm

    def reset(self, **kwargs):
        self.previous = None
        self.rows = []
        return super().reset(**kwargs)

    def apply(self, cmd, guided):
        if guided:
            self.previous = None
            return cmd
        if self.arm == "hold" and self.previous is not None:
            result, self.previous = self.previous, None
            return result
        if self.arm == "filter" and self.previous is not None:
            cmd = cmd.copy()
            cmd[0] = 0.5 * (self.previous[0] + cmd[0])
        self.previous = cmd.copy()
        return cmd

    def step(self, cmd):
        e = self.unwrapped
        guided = self.guide.final_active
        applied = self.apply(cmd, guided)
        s = e.state
        w = e.task.current_waypoint
        wp = e.task.current_waypoint_idx
        wx, wy = e.sensed_wind(s.alt)
        indicated = e.pilot_altitude, e.pilot_climb, e.sensed_lift
        dx, dy = w.x - s.x, w.y - s.y
        dist = math.hypot(dx, dy)
        # Logging-only estimate at nominal 24 m/s in current estimated wind.
        legs = [
            (
                max(0, dist - (w.radius if w.is_finish else 0)),
                dx / max(dist, 1e-6),
                dy / max(dist, 1e-6),
            )
        ]
        legs.extend(self.guide.legs[wp:])
        arrival = e.pilot_altitude
        for length, u, v in legs:
            speed = math.sqrt(max(0, 24**2 - (wx * v - wy * u) ** 2)) + wx * u + wy * v
            arrival -= length * self.guide.speeds[-1][1] / max(1, speed)
        remaining = e.task.distance_to_go(s.x, s.y)
        obs, r, term, trunc, info = self.env.step(applied)
        a = e.state
        self.rows.append(
            (
                a.x,
                a.y,
                a.alt,
                math.degrees(a.bank),
                a.airspeed,
                a.heading,
                a.vz,
                e._current_thermal_lift,
                wp,
                int(guided),
                60.0 * float(self.raw[0]),
                24 + 10.0 * float(self.raw[1]),
                60.0 * float(applied[0]),
                24 + 10.0 * float(applied[1]),
                *indicated,
                wx,
                wy,
                e._current_thermal_lift + e.wind._turb_z,
                *e._drift_off,
                dist,
                remaining,
                arrival,
            )
        )
        if term or trunc:
            self.trace = np.asarray(self.rows, dtype=np.float64)
            # DummyVecEnv resets wrappers before returning the terminal step.
            self.auxiliary = self.extra_trace() if hasattr(type(self), "extra_trace") else {}
        return obs, r, term, trunc, info


@lru_cache
def policy(name):
    weights, _, mode = profile(name)
    model, cfg = B.load_policy(weights.parent)
    return model, cfg, mode


def flight(job, control=Control, sky="shifted", levels=LEVELS, load=policy):
    family, seed, n, name, arm, out, verify = job
    model, cfg, mode = load(name)
    level = levels[family]
    args = SimpleNamespace(
        **{**cfg, "level": level, "sky_profile": sky, "speed_guidance": mode}
    )
    vec = run.make_vec(args, 1, None)
    raw = vec
    while hasattr(raw, "venv"):
        raw = raw.venv
    guide = raw.envs[0]
    while not isinstance(guide, SpeedGuidance):
        guide = guide.env
    logger = control(guide, arm)
    guide.env = logger
    raw.envs[0] = AuditedFlight(raw.envs[0], zero_reward=True)
    try:
        vec.seed(seed)
        obs = vec.reset()
        e = guide.unwrapped
        assert e.dt == 1 and e.changing_sky and e.glider.energy_exchange
        waypoints = np.array([(w.x, w.y, w.radius) for w in e.task.waypoints])
        assert len(waypoints) == n + 2
        s = e.state
        initial = [s.x, s.y, s.alt, math.degrees(s.bank), s.airspeed, s.heading]
        t = e.thermals
        thermals = np.stack(
            [
                t._thermal_x,
                t._thermal_y,
                t._thermal_radius,
                e._mean_strength,
                t._thermal_top_alt,
                e._phase,
                e._frequency,
            ],
            axis=1,
        )
        bounds = t.bounds
        meta = e.task_meta.copy()
        while True:
            act, _ = model.predict(obs, deterministic=True)
            logger.raw = act[0]
            obs, _, done, (info,) = vec.step(act)
            if done[0]:
                break
        audit = info["audit"]
        trace = logger.trace
    finally:
        vec.close()
        guide.env = logger.env
    if verify and arm == "original":
        (ref,) = replay(model, cfg, (family, level, sky, [seed]), mode, True)
        if any(ref[k] != v for k, v in audit.items()):
            raise ValueError("logging changed baseline")
    assert trace.shape == (int(audit["seconds"]), len(FIELDS))
    assert np.isfinite(trace).all() and trace[-1, 2] == audit["end_alt"]
    row = dict(family=family, seed=seed, agent=name, arm=arm, **audit)
    dest = out / f"{seed}-{name}-{arm}.npz"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(
            f,
            row=json.dumps(row),
            trace=trace,
            fields=FIELDS,
            initial=initial,
            waypoints=waypoints,
            thermals=thermals,
            bounds=bounds,
            meta=json.dumps(meta),
            **logger.auxiliary,
        )
    os.replace(tmp, dest)
    return row


def manifest():
    import numba
    import stable_baselines3

    files = [
        Path(__file__),
        *sorted((ROOT / "soaring_rl/envs").glob("*.py")),
        *[
            ROOT / "experiments" / p
            for p in (
                "run.py",
                "benchmark.py",
                "profiles.py",
                "overnight/audit.py",
                "overnight/mission.py",
                "overnight/bench.py",
                "speed_eval.py",
            )
        ],
        *[file for name in AGENTS for file in profile(name)[:2]],
    ]
    return dict(
        hashes={
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
        runtime=[
            platform.platform(),
            sys.version,
            torch.__version__,
            np.__version__,
            gym.__version__,
            stable_baselines3.__version__,
            numba.__version__,
        ],
        device="cpu",
        threads=1,
        sky="shifted",
        levels=LEVELS,
        starts=launches(),
        arms=ARMS,
        agents=AGENTS,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--jobs", type=int, default=20)
    p.add_argument("--smoke", action="store_true", help="First two starts per family only")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "manifest.json"
    content = json.dumps(manifest(), indent=2)
    if path.exists() and path.read_text() != content:
        raise ValueError("New inputs require a new output directory")
    path.write_text(content)
    start = time.perf_counter()
    jobs = []
    cases = launches()
    fingerprints = {}
    for i, (family, seed, n) in enumerate(cases[:12] if a.smoke else cases):
        for name in AGENTS:
            for arm in ARMS:
                f = a.out / f"{seed}-{name}-{arm}.npz"
                if f.exists():
                    with np.load(f) as data:
                        row = json.loads(str(data["row"]))
                    assert (row["seed"], row["agent"], row["arm"]) == (seed, name, arm)
                    assert fingerprints.setdefault(seed, row["fingerprint"]) == row["fingerprint"]
                else:
                    jobs.append((family, seed, n, name, arm, a.out, i == 0))
    print(f"{len(jobs)} flights queued", flush=True)
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=B.one_thread) as pool:
        futures = [pool.submit(flight, job) for job in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            row = f.result()
            assert fingerprints.setdefault(row["seed"], row["fingerprint"]) == row["fingerprint"]
            if i % 12 == 0 or i == len(jobs) or i == 1:
                print(f"{i}/{len(jobs)}  {time.perf_counter() - start:.1f} s", flush=True)
    print(f"Matched {len(fingerprints)} starts", flush=True)


if __name__ == "__main__":
    main()
