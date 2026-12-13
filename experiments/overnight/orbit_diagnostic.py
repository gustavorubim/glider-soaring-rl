"""Offline geometry diagnostic of rollouts, with no access from the flying policy."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO


def translated_lift(path, centres, sample):
    """Translate a fixed turn, preserving its shape; retain the actual path in the comparison."""
    points = np.asarray(path, dtype=float)
    center = points.mean(axis=0)
    taken = float(np.mean([sample(x, y) for x, y in points]))
    best = taken
    for possible in centres:
        shifted = points + (possible - center)
        best = max(best, float(np.mean([sample(x, y) for x, y in shifted])))
    return taken, best


class OrbitRecorder(gym.Wrapper):
    def reset(self, **kw):
        obs, info = super().reset(**kw)
        self.turns = []
        self.path = []
        self.direction = 0
        self.angle = 0.0
        return obs, info

    def step(self, action):
        e = self.unwrapped
        old = e.state
        old_position = e.field_xy(old.x, old.y)
        obs, reward, term, trunc, info = super().step(action)
        st = e.state
        direction = int(np.sign(st.yaw_rate)) if abs(math.degrees(st.bank)) >= 15 else 0
        if direction != self.direction or not direction:
            self.path = []
            self.angle = 0.0
        self.direction = direction
        if direction:
            if not self.path:
                self.before_energy = old.alt + old.airspeed**2 / (2 * e.glider.G)
            self.path.append((*old_position, old.alt, e._current_thermal_lift))
            self.angle += abs(st.yaw_rate) * e.dt
            if self.angle >= 2 * math.pi:
                self.record(e)
                self.angle = 0.0
                self.path = []
        if term or trunc:
            self.completed = list(self.turns)
        return obs, reward, term, trunc, info

    def record(self, e):
        arr = np.asarray(self.path)
        xy = arr[:, :2]
        center = xy.mean(axis=0)
        bounds = e.thermals.bounds
        z = float(arr[:, 2].mean())
        duration = len(arr) * e.dt
        record = dict(
            end_s=e.time,
            seconds=duration,
            mean_alt_m=z,
            min_alt_m=float(arr[:, 2].min()),
            measured_path_thermal_mps=float(arr[:, 3].mean()),
            energy_height_rate_mps=(
                e.state.alt + e.state.airspeed**2 / (2 * e.glider.G) - self.before_energy
            )
            / duration,
        )
        # Wrapping can make the arithmetic centre meaningless. All translated
        # sample points must also remain inside the field's own coordinate box.
        x0, y0, x1, y1 = bounds
        if np.ptp(xy[:, 0]) > (x1 - x0) / 2 or np.ptp(xy[:, 1]) > (y1 - y0) / 2:
            self.turns.append(dict(**record, status="wrapped"))
            return
        field = e.thermals
        distance = np.hypot(field._thermal_x - center[0], field._thermal_y - center[1])
        valid = (
            (distance <= 600)
            & field._thermal_active
            & (field._thermal_base_alt < z)
            & (field._thermal_top_alt > z)
        )
        indices = np.flatnonzero(valid)
        near = indices[np.argsort(distance[indices])[:3]]
        phase = xy[np.linspace(0, len(xy), min(16, len(xy)), endpoint=False, dtype=int)]
        options = []
        for i in near:
            candidate = np.array([field._thermal_x[i], field._thermal_y[i]])
            offset = phase + candidate - phase.mean(axis=0)
            if (
                (offset[:, 0] >= x0)
                & (offset[:, 0] <= x1)
                & (offset[:, 1] >= y0)
                & (offset[:, 1] <= y1)
            ).all():
                options.append(candidate)
        actual, best = translated_lift(phase, options, lambda x, y: field.get_lift(x, y, z))
        self.turns.append(
            dict(
                **record,
                status="scored",
                nearby_centers=len(options),
                active_centers_within_600m=len(indices),
                actual_frozen_lift_mps=actual,
                best_translated_lift_mps=best,
                translation_gain_mps=best - actual,
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    eng = a.engine.resolve()
    sys.path[:0] = [str(eng / "experiments"), str(eng), str(Path(__file__).resolve().parent)]
    import run
    from lab import digest, read_rows

    from overnight.audit import AuditedFlight
    from overnight.panels import cases

    torch.set_num_threads(1)
    c = json.loads((root / "state.json").read_text())["registry"][a.policy]
    cfg = json.loads(Path(c["config"]).read_text())
    model = PPO.load(c["model"], device="cpu")
    source = root / "bench/rank" / (a.policy + ".csv")
    receipt = json.loads(source.with_suffix(".json").read_text())
    if (
        digest(source) != receipt["result_sha256"]
        or receipt["identity"]["model"] != digest(c["model"])
        or receipt["identity"]["config"] != digest(c["config"])
    ):
        raise ValueError("different source ranking")
    ref = {(x["condition"], x["seed"]): x for x in read_rows(source)}
    groups = {}
    for label, level, sky, seed in cases("rank"):
        if level in ("night:ordinary", "night:sparse", "night:wind", "night:combined"):
            groups.setdefault((label, level, sky), []).append(seed)
    turns = []
    flights = []
    for (label, level, sky), seeds in groups.items():
        vec = run.make_vec(
            SimpleNamespace(
                **{**cfg, "level": level, "sky_profile": sky, "speed_guidance": "route"}
            ),
            1,
            None,
        )
        raw = vec
        while hasattr(raw, "venv"):
            raw = raw.venv
        recorder = OrbitRecorder(AuditedFlight(raw.envs[0], zero_reward=True))
        raw.envs[0] = recorder
        try:
            for seed in seeds[:4]:
                vec.seed(seed)
                obs = vec.reset()
                while True:
                    act, _ = model.predict(obs, deterministic=True)
                    obs, _, done, (info,) = vec.step(act)
                    if done[0]:
                        break
                s = info["audit"]
                expected = ref[label, str(seed)]
                if any(
                    str(s[k]) != expected[k]
                    for k in ("fingerprint", "outcome", "seconds", "points", "low_s")
                ):
                    raise ValueError("diagnostic diverged from original scored flight")
                for j, x in enumerate(recorder.completed):
                    turns.append(dict(policy=a.policy, condition=label, seed=seed, orbit=j, **x))
                flights.append(
                    dict(
                        policy=a.policy,
                        condition=label,
                        seed=seed,
                        outcome=s["outcome"],
                        seconds=s["seconds"],
                        orbits=len(recorder.completed),
                    )
                )
        finally:
            vec.close()
        print(label, len(flights), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for kind, records in (("orbits", turns), ("flights", flights)):
        with (a.out / (kind + ".csv")).open("w", newline="") as f:
            fields = list(dict.fromkeys(k for x in records for k in x))
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    main()
