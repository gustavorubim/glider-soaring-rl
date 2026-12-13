"""Measure speed, sustained circling, course tracking, and ground clearance on seeded tasks."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from stable_baselines3 import PPO


class FlightMetrics:
    """Classify complete same-direction turning runs retrospectively, including sinking turns."""

    def __init__(self, state, reserve):
        self.x, self.y, self.heading = state.x, state.y, state.heading
        self.reserve = reserve
        self.min_alt = state.alt
        self.low_s = self.straight_s = self.circle_s = self.distance = 0.0
        self.turn_s = self.angle = 0.0
        self.direction = 0

    def end_turn(self):
        if self.angle >= math.radians(270):
            self.circle_s += self.turn_s
        self.turn_s = self.angle = 0.0

    def step(self, info, wp, dt):
        x, y = info["position"]
        dx, dy = x - self.x, y - self.y
        distance = math.hypot(dx, dy)
        self.distance += distance
        h = math.radians(info["heading"])
        turn = math.remainder(h - self.heading, 2 * math.pi)
        bank = info["bank_angle"]
        direction = (1 if turn > 0 else -1) if abs(bank) >= 15 and abs(turn) > 1e-8 else 0
        if direction != self.direction:
            self.end_turn()
        if direction:
            self.angle += abs(turn)
            self.turn_s += dt
        self.direction = direction
        if wp is not None and abs(bank) < 15 and distance > 0:
            cx, cy = wp.x - self.x, wp.y - self.y
            if dx * cx + dy * cy > math.cos(math.radians(15)) * math.hypot(cx, cy) * distance:
                self.straight_s += dt
        self.min_alt = min(self.min_alt, info["altitude"])
        if info["altitude"] < self.reserve:
            self.low_s += dt
        self.x, self.y, self.heading = x, y, h


def evaluate(model, cfg, mode, bucket, first_seed, count, reserve_margin=150.0, external=False):
    import run  # chosen simulator checkout for standalone replays

    args = SimpleNamespace(
        **{
            **cfg,
            "level": "test:" + bucket,
            "speed_guidance": "off" if external else mode,
            "reserve_margin": reserve_margin,
        }
    )
    vec = run.make_vec(args, 1, None)
    if external and mode != "off":
        # Reuse this experiment's controller with the other revision's native
        # observations, dynamics and scoring. The policy weights are identical.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "soaring_rl/envs"))
        from speed_guidance import SpeedGuidance

        raw = vec
        while hasattr(raw, "venv"):
            raw = raw.venv
        raw.envs = [SpeedGuidance(env, mode, reserve_margin) for env in raw.envs]
    rows = []
    try:
        for seed in range(first_seed, first_seed + count):
            vec.seed(seed)
            obs = vec.reset()
            env = run.base_env(vec)
            dt, limit, floor = env.dt, env.max_time, env.min_altitude
            meta = env.task_meta.copy()
            metrics = FlightMetrics(env.state, floor + reserve_margin)
            while True:
                wp = env.task.current_waypoint
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, (info,) = vec.step(action)
                metrics.step(info, wp, dt)
                if done[0]:
                    break
            metrics.end_turn()
            if info["altitude"] < floor:
                outcome = "landed_out"
            elif info["task_finished"]:
                outcome = "finished"
            elif info.get("outcome") == "timeout" or info["TimeLimit.truncated"]:
                outcome = "timeout"
            else:
                raise RuntimeError("Unclassified episode ending")
            seconds = info["time"]
            finished = outcome == "finished"
            rows.append(
                dict(
                    bucket=bucket,
                    seed=seed,
                    outcome=outcome,
                    seconds=seconds,
                    limit_s=limit,
                    task_km=meta["total_km"],
                    wind=meta["wind_speed"],
                    density=meta["thermal_density"],
                    radius=meta["thermal_radius"],
                    shape=meta["shape"],
                    path_km=metrics.distance / 1000,
                    progress=1 - info["distance_to_go"] / info["task_distance"],
                    scored_time=min(seconds / limit, 1.0) if finished else 1.0,
                    circle_s=metrics.circle_s,
                    straight_s=metrics.straight_s,
                    min_agl=metrics.min_alt,
                    arrival_agl=info["altitude"],
                    low_s=metrics.low_s,
                    reserve_agl=floor + reserve_margin,
                    safe_finish=int(finished and metrics.min_alt >= floor + reserve_margin),
                    climbed_m=info["total_climb"],
                )
            )
    finally:
        vec.close()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--mode", choices=["off", "final", "cruise", "route"])
    p.add_argument("--reserve-margin", type=float, help="reserve in metres above the landout floor")
    p.add_argument("--bucket", required=True)
    p.add_argument("--first-seed", type=int, required=True)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--sim-root", type=Path, help="optional independent simulator checkout for a frozen replay"
    )
    a = p.parse_args()
    if a.episodes < 1:
        p.error("--episodes must be positive")
    if a.sim_root:
        sys.path.insert(0, str(a.sim_root.resolve() / "experiments"))
    torch.set_num_threads(1)
    cfg = json.loads(a.config.read_text())
    rows = evaluate(
        PPO.load(a.model, device="cpu"),
        cfg,
        a.mode or cfg.get("speed_guidance", "off"),
        a.bucket,
        a.first_seed,
        a.episodes,
        cfg.get("reserve_margin", 150.0) if a.reserve_margin is None else a.reserve_margin,
        external=bool(a.sim_root),
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
