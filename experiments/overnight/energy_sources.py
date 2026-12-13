"""Account for thermal lift, drag and horizontal wind changes over entire audited flights."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO


def shear_height(old_vx, old_vy, old_wx, old_wy, new_wx, new_wy, g):
    # Evaluate both airspeeds at the same old ground velocity.
    du = new_wx - old_wx
    dv = new_wy - old_wy
    return (du * du + dv * dv - 2 * ((old_vx - old_wx) * du + (old_vy - old_wy) * dv)) / (2 * g)


class EnergyLedger(gym.Wrapper):
    def __init__(self, env, still):
        super().__init__(env)
        self.still = still

    def reset(self, **kw):
        obs, info = super().reset(**kw)
        e = self.unwrapped
        s = e.state
        if not e.changing_sky:
            raise ValueError("energy-exchanging aircraft required")
        if self.still:
            if len(e.thermals._thermal_x):
                raise ValueError("thermal present in shear control")
            e.wind.turbulence_intensity = 0.0
        self.initial = s.alt + s.airspeed**2 / (2 * e.glider.G)
        self.thermal = self.vertical = self.shear = self.drag = self.highest_gain = 0.0
        self.max_residual = 0.0
        return obs, info

    def step(self, action):
        e = self.unwrapped
        old = e.state
        obs, reward, term, trunc, info = super().step(action)
        s = e.state
        g = e.glider
        if self.still and (e._current_thermal_lift != 0.0 or e.wind._turb_z != 0.0):
            raise ValueError("vertical energy source in no-lift control")
        self.thermal += e.dt * e._current_thermal_lift
        self.vertical += e.dt * e.wind._turb_z
        self.shear += shear_height(old.vx, old.vy, old.wind_x, old.wind_y, s.wind_x, s.wind_y, g.G)
        self.drag += e.dt * g.get_sink_rate(s.airspeed, s.bank)
        change = s.alt + s.airspeed**2 / (2 * g.G) - self.initial
        self.highest_gain = max(self.highest_gain, change)
        residual = change - (self.thermal + self.vertical + self.shear - self.drag)
        self.max_residual = max(self.max_residual, abs(residual))
        if self.max_residual > 1e-5:
            raise ValueError(
                "whole-flight energy budget differs from independently accumulated sources"
            )
        if term or trunc:
            info["energy_ledger"] = dict(
                initial_energy_height_m=self.initial,
                final_energy_change_m=change,
                thermal_gain_m=self.thermal,
                vertical_gust_gain_m=self.vertical,
                horizontal_wind_work_m=self.shear,
                drag_loss_m=self.drag,
                highest_energy_gain_vs_start_m=self.highest_gain,
                max_running_residual_m=self.max_residual,
            )
        return obs, reward, term, trunc, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = a.root.resolve()
    eng = a.engine.resolve()
    sys.path[:0] = [str(eng / "experiments"), str(eng), str(Path(__file__).resolve().parent)]
    import run

    from overnight.audit import AuditedFlight
    from overnight.panels import cases
    from soaring_rl.envs.observed_wind import catalogue

    torch.set_num_threads(1)
    cycle = a.policy == "pitch_cycle"
    ident = "cap" if cycle else a.policy
    c = json.loads((r / "state.json").read_text())["registry"][ident]
    if hashlib.sha256(Path(c["model"]).read_bytes()).hexdigest() != c["sha256"]:
        raise ValueError("different model")
    if hashlib.sha256(Path(c["config"]).read_bytes()).hexdigest() != c["config_sha256"]:
        raise ValueError("different model configuration")
    cfg = json.loads(Path(c["config"]).read_text())
    model = None if cycle else PPO.load(c["model"], device="cpu")
    rank = {
        (x["condition"], x["seed"]): x
        for x in csv.DictReader((r / "bench/rank" / (ident + ".csv")).open())
    }
    cases_to_run = [
        ("no_lift_measured_wind", "night:still", "sonde_dev", 92000000 + i, True)
        for i in range(len(catalogue()[1]["development"]))
    ]
    if not cycle:
        for label, level, sky, seed in cases("rank"):
            if (
                level in ("night:ordinary", "night:wind", "night:sparse", "night:combined")
                and seed % 1000 < 2
            ):
                cases_to_run.append((label, level, sky, seed, False))
    rows = []
    for label, level, sky, seed, still in cases_to_run:
        mode = "off" if cycle else "route"
        vec = run.make_vec(
            SimpleNamespace(**{**cfg, "level": level, "sky_profile": sky, "speed_guidance": mode}),
            1,
            None,
        )
        raw = vec
        while hasattr(raw, "venv"):
            raw = raw.venv
        raw.envs[0] = EnergyLedger(AuditedFlight(raw.envs[0], zero_reward=True), still)
        try:
            vec.seed(seed)
            obs = vec.reset()
            t = 0
            while True:
                if cycle:
                    f = obs[0].reshape(4, -1)[-1]
                    act = np.asarray(
                        [
                            [
                                np.clip(1.2 * math.atan2(f[0], f[1]), -0.60, 0.60),
                                1.0 if (t // 15) % 2 else -1.0,
                            ]
                        ],
                        dtype=np.float32,
                    )
                else:
                    act, _ = model.predict(obs, deterministic=True)
                obs, _, done, (info,) = vec.step(act)
                t += 1
                if done[0]:
                    break
            result = info["audit"]
            if not still:
                expected = rank[label, str(seed)]
                if any(
                    expected[k] != str(result[k])
                    for k in ("fingerprint", "outcome", "seconds", "low_s", "points")
                ):
                    raise ValueError(
                        "energy-instrumented development flight differs from the canonical score"
                    )
            rows.append(
                dict(
                    policy=a.policy,
                    condition=label,
                    seed=seed,
                    sounding_day=result.get("sounding_day", ""),
                    outcome=result["outcome"],
                    seconds=result["seconds"],
                    progress=result["progress"],
                    task_km=result["km"],
                    **info["energy_ledger"],
                )
            )
        finally:
            vec.close()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    receipt = dict(
        policy=a.policy,
        model_sha256=None if cycle else c["sha256"],
        config_sha256=c["config_sha256"],
        engine_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=eng, text=True
        ).strip(),
        rows=len(rows),
        sha256=hashlib.sha256(a.out.read_bytes()).hexdigest(),
    )
    a.out.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
