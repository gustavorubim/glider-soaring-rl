"""Forecast-only declarations and a seasonally varying, explicitly imperfect simulator."""

import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from cockpit_train import digest, study
from day_extensions import CONFIG, afternoon
from day_world import Motor, PilotPanel, archive
from realism_flights import aggregate, discrepancy, metrics
from season_weather import REPORT, ROOT, VARS

from soaring_rl.envs.realism import Background, ColumnField, RealisticSoaringEnv
from soaring_rl.envs.task_generator import TaskDistribution

OUT = ROOT / "experiments/results/season"
CHALLENGES = ("weaker", "blue", "wind", "decay", "low", "outage")
EXTREMES = ("narrow", "gale", "sparse", "still")
MIX = ("primary",) * 6 + ("challenge",) * 3 + ("stress",)


@dataclass(frozen=True)
class Plan:
    day: str
    split: str
    hour: int
    close: int
    km: int
    points: int
    index: float


def plan(day, split, wx):
    """Uses only the forecast hours in hand at 17 UTC. No seed, truth or pilot."""
    best = None
    for h in (17, 18, 19):
        u, v, z, c, q = wx[h]
        if z < 900 or q < 140 or math.hypot(u, v) > 9:
            continue
        rates = []
        for slot in range(h, 23):
            u, v, z, c, q = wx[slot]
            wind = math.hypot(u, v)
            if z < 700 or q < 80 or wind > 10:
                break
            quality = (min(z, 2200) / 1500 * min(q, 500) / 300) ** (1 / 3)
            rates.append(29 * quality * max(0.45, 1 - 0.047 * wind))
        if len(rates) < 2:
            continue
        # Remove a half-hour and 15 percent of the resulting distance.
        budget = 0.85 * (sum(rates) - 0.5 * rates[-1])
        distance = min(120, 5 * int(budget // 5))
        if distance < 30:
            continue
        proposal = Plan(day, split, h, h + len(rates), distance, 1 + int(day) % 3, round(budget, 3))
        if best is None or proposal.km > best.km:
            best = proposal
    return best


@lru_cache(2)
def table(file="weather.csv"):
    df = pd.read_csv(REPORT / file, dtype={"day": str})
    days = {}
    for day, group in df.groupby("day"):
        if (
            len(group) != 7
            or set(group.hour) != set(range(17, 24))
            or group.split.nunique() != 1
            or (group.receipt > group.issue + 14400).any()
            or not np.isfinite(group[list(VARS)]).all().all()
        ):
            raise ValueError(f"Invalid weather {day}")
        wx = {r.hour: tuple(getattr(r, k) for k in VARS) for r in group.itertuples()}
        split = group.split.iloc[0]
        if split == "train" and day.startswith("2024"):
            split = "probability"
        days[day] = wx, plan(day, split, wx), split
    return days


@lru_cache(1)
def model_name():
    return json.loads((REPORT / "calibration.json").read_text())["selected"]


def context(p, wx):
    u, v, z, c, q = wx[p.hour]
    return np.float32(
        [u / 10, v / 10, z / 2000, c / 100, q / 500, p.km / 60, (p.close - p.hour) / 3]
    )


class Sky(RealisticSoaringEnv):
    """Fixed known task. Hidden residuals and adverse perturbations enter only physics."""

    def __init__(self, p, wx, seed, change="normal", mode=None):
        if change not in (*CHALLENGES, *EXTREMES, "normal"):
            raise ValueError(change)
        r, d, qmult, cvis, zmult, self.layer, self.exponent = CONFIG[mode or model_name()]
        u, v, z, c, q = wx[p.hour]
        a, b, k, w, j = np.random.default_rng([seed, 512]).standard_normal(5)
        z = float(np.clip(z * math.exp(0.10 * k), 500, 2900))
        radius = float(np.clip(0.27 * z * math.exp(0.075 * j), 215, 550))
        density = 0.30 * (450 / radius) ** 2 * d
        radius *= r
        c = float(np.clip(c / 100 + 0.12 * w, 0, 1))
        if change == "blue":
            c = 0.0
        if change == "weaker":
            qmult *= 0.65
        if change == "sparse":
            density *= 0.2
        if change == "narrow":
            radius, density = 100.0, 2.0
        if change == "still":
            q = 0.0
        if change in ("wind", "gale"):
            length = math.hypot(u, v)
            speed = length + 3 if change == "wind" else 13.0
            u, v = (speed * u / length, speed * v / length) if length else (speed, 0)
        bg = Background(
            at_750=(u + 0.65 * a, v + 0.65 * b),
            depth_m=z * zmult,
            cloud_fraction=min(1, c * cvis),
            heat_w_m2=float(np.clip(q * math.exp(0.09 * k - 0.08 * w), 0, 1400)),
            strength_scale=2 * qmult,
        )
        self.change = change
        self.power = [max(1.0, wx[h][2] * wx[h][4]) for h in range(p.hour, p.close + 1)]
        self.hours = np.arange(len(self.power))
        dist = TaskDistribution(
            n_turnpoints=(p.points,),
            total_km=(p.km, p.km),
            thermal_density=(density,) * 2,
            thermal_radius=(radius,) * 2,
            time_limit_s=((p.close - p.hour) * 3600,) * 2,
        )

        def sample(rng):
            return dict(dist(rng), recovery_launch=change == "low")

        super().__init__(background=bg, task_sampler=sample, energy_exchange=True)

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self._drift_height = self.layer
        self.initial_peak = self.thermals.peak.copy()
        self.initial_cloud = self.thermals.cloud_strength.copy()
        return result

    def _age_thermals(self, time):
        if isinstance(self.thermals, ColumnField):
            power = np.interp(time / 3600, self.hours, self.power)
            factor = (power / self.power[0]) ** self.exponent
            if self.change == "decay":
                factor *= max(0.2, min(1.0, 1 - (time - 600) / 1800))
            self.thermals.peak[:] = self.initial_peak * factor
            self.thermals.cloud_strength[:] = self.initial_cloud * factor
        super()._age_thermals(time)


@torch.inference_mode()
def replay(job):
    split, day, mode, seed = job
    wx = archive()[split][day].copy()
    for h in [20, 21]:
        wx[h] = (0.0, 0.0, 1000.0, 0.0, afternoon()[day + f"T{h}"] / 1000)
    p = Plan(day, split, 18, 21, 60, 1 + seed % 3, 0)
    e = Sky(p, wx, seed, mode=mode)
    # Set the last two power samples to the exact archived heat-depth products.
    panel = PilotPanel(e, groups=())
    audit = study.AuditedFlight(panel, zero_reward=True)
    audit.reset(seed=seed)
    motor = Motor()
    trace = []
    while e.time < 1800:
        _, _, term, trunc, _ = audit.step(motor.read(panel.frame))
        if e.step_count % 5 == 0:
            trace.append((e.time, e.state.x, e.state.y, e.state.alt))
        if term or trunc:
            break
    audit.close()
    return metrics(*np.array(trace).T)


def calibrate(workers):
    ref = pd.read_csv(ROOT / "docs/realism/observed.csv").set_index("day")
    records = []
    winner = None
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for split in ("development", "validation", "test"):
            modes = list(CONFIG) if split == "development" else sorted({winner, "stationary"})
            jobs = [
                (split, day, m, 371000000 + 1000 * list(ref.index).index(day) + i)
                for day in archive()[split]
                for m in modes
                for i in range(8)
            ]
            tracks = list(pool.map(replay, jobs))
            for n in range(0, len(jobs), 8):
                _, day, m, _ = jobs[n]
                row = aggregate(tracks[n : n + 8])
                records.append(
                    dict(split=split, day=day, mode=m, loss=discrepancy(row, ref.loc[day]), **row)
                )
            df = pd.DataFrame(records)
            if split == "development":
                losses = df.groupby("mode").loss.mean()
                winner = losses.idxmin()
                print(losses, flush=True)
                (REPORT / "calibration.json").write_text(
                    json.dumps(
                        dict(
                            selected=winner,
                            loss=losses.to_dict(),
                            source=digest(ROOT / "docs/realism/observed.csv"),
                        ),
                        indent=2,
                    )
                    + "\n"
                )
    df.to_csv(REPORT / "calibration.csv", index=False)
    print(df.groupby(["split", "mode"]).loss.mean())


def freeze():
    records = []
    for day, (wx, p, split) in table().items():
        row = asdict(p) if p else dict(day=day, split=split, km=0)
        records.append(dict(**row, launch=int(bool(p))))
    df = pd.DataFrame(records)
    df.to_csv(REPORT / "offers.csv", index=False)
    print(df.groupby("split").agg(dict(day="size", launch="sum", km="mean")))
    print(df.query("launch==1").groupby("split").km.describe())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["calibrate", "freeze"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    REPORT.mkdir(exist_ok=True, parents=True)
    if args.action == "calibrate":
        calibrate(args.workers)
    else:
        freeze()
