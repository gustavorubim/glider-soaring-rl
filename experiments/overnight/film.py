"""Render a pair of actual audited flights; verify their results before animating."""

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import matplotlib
import numpy as np
import torch
from stable_baselines3 import PPO

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle


class Trace(gym.Wrapper):
    def __init__(self, env, observe=None):
        super().__init__(env)
        self.observe = observe

    def reset(self, **kw):
        obs, info = super().reset(**kw)
        e = self.unwrapped
        self.wps = [(p.x, p.y, p.radius) for p in e.task.waypoints]
        self.track = [(0.0, e.state.x, e.state.y, e.state.alt, e.state.airspeed, 0.0, 0.0)]
        if self.observe is not None:
            self.observe(e)
        return obs, info

    def step(self, action):
        obs, r, t, h, info = self.env.step(action)
        e = self.unwrapped
        s = e.state
        self.track.append(
            (e.time, s.x, s.y, s.alt, s.airspeed, math.degrees(s.bank), e.pilot_climb)
        )
        if self.observe is not None:
            self.observe(e)
        if t or h:
            self.completed = (np.array(self.track), self.wps, info["audit"])
        return obs, r, t, h, info


def record(
    run,
    audit,
    cand,
    level,
    sky,
    seed,
    expected,
    mode="route",
    *,
    energy_exchange=False,
    pilot_kind="ppo",
    observe=None,
):
    if pilot_kind not in ("ppo", "thermal", "direct"):
        raise ValueError("unrecognized replay pilot")
    cfg = json.loads(Path(cand["config"]).read_text())
    args = SimpleNamespace(**{**cfg, "level": level, "sky_profile": sky, "speed_guidance": mode})
    vec = (
        run.make_vec(args, 1, None, energy_exchange=True)
        if energy_exchange
        else run.make_vec(args, 1, None)
    )
    raw = vec
    while hasattr(raw, "venv"):
        raw = raw.venv
    trace = Trace(audit(raw.envs[0]), observe=observe)
    raw.envs[0] = trace
    try:
        if pilot_kind == "ppo":
            model = PPO.load(cand["model"], device="cpu")
        else:
            from pretrain_demos import ThermalPilot
            from scripted_controls import cockpit_action

            pilot = ThermalPilot(lift_on=0.8 if pilot_kind == "thermal" else math.inf)
        vec.seed(seed)
        obs = vec.reset()
        while True:
            if pilot_kind == "ppo":
                act, _ = model.predict(obs, deterministic=True)
            else:
                act = cockpit_action(pilot, trace.unwrapped)
            obs, _, done, _ = vec.step(act)
            if done[0]:
                break
        track, wps, result = trace.completed
        keys = ["fingerprint", "outcome", "seconds", "points", "low_s"]
        keys.extend(k for k in ("circle_s", "straight_s") if k in expected)
        if any(str(result[k]) != expected[k] for k in keys):
            raise ValueError("video differs from scored episode")
        return track, wps, result
    finally:
        vec.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--modes", nargs=2, choices=("off", "route"), default=("route", "route"))
    p.add_argument(
        "--aircraft", nargs=2, choices=("default", "coupled"), default=("default", "default")
    )
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument(
        "--scores", type=Path, required=True, help="directory of one scored CSV per policy"
    )
    p.add_argument(
        "--policy-kinds", nargs=2, choices=("ppo", "thermal", "direct"), default=("ppo", "ppo")
    )
    p.add_argument("--policies", nargs=2, required=True)
    p.add_argument("--labels", nargs=2, required=True)
    p.add_argument("--condition", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--title", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    sys.path.insert(0, str(a.engine / "experiments"))
    import run

    from overnight.audit import AuditedFlight

    registry = json.loads(a.registry.read_text())["registry"]
    level, sky = (
        a.condition.split("@") if "@" in a.condition else ("test:" + a.condition, "reference")
    )
    flights = []
    for n, mode, aircraft, kind in zip(
        a.policies, a.modes, a.aircraft, a.policy_kinds, strict=True
    ):
        rows = csv.DictReader((a.scores / (n + ".csv")).open())
        expected = next(
            x for x in rows if x["seed"] == str(a.seed) and x["condition"] == a.condition
        )
        flights.append(
            record(
                run,
                AuditedFlight,
                registry[n],
                level,
                sky,
                a.seed,
                expected,
                mode,
                energy_exchange=aircraft == "coupled",
                pilot_kind=kind,
            )
        )
    if flights[0][2]["fingerprint"] != flights[1][2]["fingerprint"]:
        raise ValueError("different skies")
    fig = plt.figure(figsize=(10.5, 6.7), dpi=100)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.4, 1.0])
    axes = [fig.add_subplot(gs[0, i]) for i in (0, 1)]
    alt = fig.add_subplot(gs[1, :])
    colors = ("#26738a", "#bc6530")
    allpos = np.concatenate(
        [f[0][:, 1:3] / 1000 for f in flights] + [np.array(flights[0][1])[:, :2] / 1000]
    )
    lo = allpos.min(0) - 3
    hi = allpos.max(0) + 3
    T = max(f[0][-1, 0] for f in flights)
    high = max(f[0][:, 3].max() for f in flights)
    paths = []
    dots = []
    heights = []
    status = []
    for i, (tr, wps, res) in enumerate(flights):
        ax = axes[i]
        x, y, _ = np.array(wps).T / 1000
        ax.plot(x, y, ":", lw=1, color="#8b9094")
        for j, (xx, yy, rr) in enumerate(wps):
            if j == len(wps) - 1:
                continue
            ax.add_patch(
                Circle((xx / 1000, yy / 1000), rr / 1000, fill=False, lw=0.8, color="#56656a")
            )
            ax.annotate(
                "Start / finish" if j == 0 else f"TP{j}",
                (xx / 1000, yy / 1000),
                xytext=(3, 4),
                textcoords="offset points",
                fontsize=8,
            )
        ax.set(
            xlim=(lo[0], hi[0]),
            ylim=(lo[1], hi[1]),
            aspect="equal",
            xlabel="East (km)",
            ylabel="North (km)",
        )
        ax.set_title(
            f"{a.labels[i]}  ·  {res['outcome'].replace('_', ' ')}", color=colors[i], fontsize=11
        )
        paths.append(ax.plot([], [], color=colors[i], lw=1.35)[0])
        dots.append(ax.plot([], [], "o", ms=4, color=colors[i])[0])
        heights.append(alt.plot([], [], color=colors[i], label=a.labels[i], lw=1.35)[0])
        status.append(
            ax.text(
                0.02,
                0.02,
                "",
                transform=ax.transAxes,
                va="bottom",
                fontsize=8,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
            )
        )
    alt.axhline(150, color="#b44233", lw=0.8, ls="--", label="Landout floor")
    alt.axhline(300, color="#9d7924", lw=0.8, ls=":", label="300 m reserve")
    alt.set(
        xlim=(0, T / 60),
        ylim=(0, high + 120),
        xlabel="Elapsed simulated time (minutes)",
        ylabel="Altitude (m AGL)",
    )
    alt.legend(loc="upper right", fontsize=8, ncol=2, framealpha=0.85)
    alt.grid(alpha=0.18)
    fig.suptitle(f"{a.title}  ·  {flights[0][2]['km']:.0f} km  ·  seed {a.seed}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    def draw(k):
        for i, (tr, _, res) in enumerate(flights):
            j = min(int(k), len(tr) - 1)
            paths[i].set_data(tr[: j + 1, 1] / 1000, tr[: j + 1, 2] / 1000)
            dots[i].set_data([tr[j, 1] / 1000], [tr[j, 2] / 1000])
            heights[i].set_data(tr[: j + 1, 0] / 60, tr[: j + 1, 3])
            if j == len(tr) - 1:
                s = f"{res['seconds'] / 60:.1f} min  ·  min {res['min_alt']:.1f} m\n{res['circle_s'] / 60:.1f} min circling"
            else:
                s = f"{tr[j, 0] / 60:.1f} min  ·  {tr[j, 3]:.0f} m\n{tr[j, 4]:.1f} m/s airspeed  ·  {tr[j, 6]:+.1f} m/s vario"
            status[i].set_text(s)

    frames = list(np.linspace(0, T, 100, dtype=int)) + [int(T)] * 8
    a.out.parent.mkdir(parents=True, exist_ok=True)
    raw = a.out.with_suffix(".raw.gif")
    FuncAnimation(fig, draw, frames=frames, blit=False).save(raw, writer=PillowWriter(fps=8))
    plt.close(fig)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(raw),
            "-vf",
            "split[x][y];[x]palettegen=max_colors=96[p];[y][p]paletteuse=dither=bayer",
            "-loop",
            "0",
            str(a.out),
        ],
        check=True,
    )
    raw.unlink()
    print(json.dumps([f[2] for f in flights]))


if __name__ == "__main__":
    main()
