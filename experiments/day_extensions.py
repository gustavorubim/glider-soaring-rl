"""Independent weather calibration and alternative destination diagnostics."""

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from day_world import REPORT, Day, Motor, PilotPanel, archive, offers, study
from realism_flights import aggregate, discrepancy, metrics

from soaring_rl.envs.realism import ColumnField
from soaring_rl.envs.task import TriangleTask, Waypoint

# Radius, density, strength, cue visibility, ceiling, advection layer and
# convective power exponent. Limited joint hypotheses, not identified coefficients.
CONFIG = {
    "stationary": (1, 1, 1, 1, 1, 1000, 0),
    "diurnal": (1, 1, 1, 1, 1, 1000, 1 / 3),
    "compact": (0.8, 1.5, 1.1, 0.8, 0.95, 750, 1 / 3),
    "broken": (0.85, 1.2, 1.2, 0.6, 1.05, 750, 0.5),
    "broad": (1.15, 0.75, 0.95, 1.2, 1.1, 1200, 1 / 3),
    "sparse": (0.9, 0.8, 1.2, 1.15, 1.1, 1200, 0.5),
}


@lru_cache(None)
def afternoon():
    with (REPORT / "afternoon.csv").open() as f:
        return {r["utc"][:13]: float(r["heat_w_m2"]) * float(r["pbl_m"]) for r in csv.DictReader(f)}


class Evolving(Day):
    def __init__(self, case, mode):
        super().__init__(case)
        r, d, q, c, z, self.layer, self.exponent = CONFIG[mode]
        row = archive()[case[0]][case[1]]
        self.power = [row[h][2] * row[h][4] for h in [18, 19]] + [
            afternoon()[case[1] + f"T{h}"] for h in [20, 21]
        ]
        self.background = replace(
            self.background,
            depth_m=self.background.depth_m * z,
            strength_scale=self.background.strength_scale * q,
            cloud_fraction=min(1, self.background.cloud_fraction * c),
        )
        sampler = self.task_sampler

        def scaled(rng):
            opts = sampler(rng)
            opts["thermal_radius"] *= r
            opts["thermal_density"] *= d
            return opts

        self.task_sampler = scaled

    def reset(self, **kw):
        result = super().reset(**kw)
        self._drift_height = self.layer
        self.initial_peak = self.thermals.peak.copy()
        self.initial_cloud = self.thermals.cloud_strength.copy()
        return result

    def _age_thermals(self, time):
        if isinstance(self.thermals, ColumnField):
            h = self.case[3]
            power = np.interp(h + time / 3600, [18, 19, 20, 21], self.power)
            scale = (power / self.power[h - 18]) ** self.exponent
            self.thermals.peak[:] = self.initial_peak * scale
            self.thermals.cloud_strength[:] = self.initial_cloud * scale
        super()._age_thermals(time)


def divert(audit, mode, *, panel=None):
    panel = audit.env if panel is None else panel
    e = panel.unwrapped
    a = panel.frame.panel
    points = [(0.0, 0.0)]
    if mode == "nearest":
        for p, q in zip(e.task.waypoints, e.task.waypoints[1:]):
            points.extend([(p.x, p.y), ((p.x + q.x) / 2, (p.y + q.y) / 2)])
    x, y = min(points, key=lambda p: math.hypot(p[0] - a.east, p[1] - a.north))
    home = (x, y) == (0.0, 0.0)
    # Replace only the outstanding objective; keep position, weather, clock and audit.
    start = Waypoint(a.east, a.north, 500, is_start=True)
    end = Waypoint(x, y, 500, is_finish=True)
    d = max(1, end.distance_to(a.east, a.north))
    e.task = TriangleTask(
        [start, end], d, current_waypoint_idx=1, started=True, start_time=e.task.start_time
    )
    e.task._precompute_distances()
    e._cached_nav_info = None
    panel.legs = ((d, end.bearing_from(a.east, a.north)),)
    audit.idx = 1
    audit.waypoints = [(w.x, w.y, w.radius) for w in e.task.waypoints]
    return "home" if home else "alternate"


@torch.inference_mode()
def simulate(job):
    case, mode, window = job
    diversion = mode in ("home", "nearest")
    e = Day(case) if diversion else Evolving(case, mode)
    pilot = PilotPanel(e, groups=())
    audit = study.AuditedFlight(pilot, zero_reward=True)
    audit.reset(seed=case[2])
    motor = Motor()
    destination = "course"
    trace = []
    while True:
        a = pilot.frame.panel
        if (
            diversion
            and destination == "course"
            and a.tick >= 300
            and a.altitude < 500
            and pilot.frame.nav.started
        ):
            destination = divert(audit, mode)
        # The new declaration reaches the instruments on the next tick.
        _, _, term, trunc, info = audit.step(motor.read(pilot.frame))
        s = e.state
        if e.step_count % 5 == 0:
            trace.append([e.time, s.x, s.y, s.alt])
        if term or trunc or (window and e.time >= 1800):
            break
    audit.close()
    if window:
        return metrics(*np.array(trace).T)
    r = info["audit"]
    assert r["energy_error"] < 1e-6
    return dict(
        day=case[1],
        seed=case[2],
        mode=mode,
        destination=destination,
        completed=int(destination == "course" and r["outcome"] == "finished"),
        reached=int(destination != "course" and r["outcome"] == "finished"),
        reserve=r["safe"],
        outcome=r["outcome"],
        seconds=r["seconds"],
        min_alt=r["min_alt"],
        fingerprint=r["fingerprint"],
    )


def calibrate(pool):
    observed = pd.read_csv(study.ROOT / "docs/realism/observed.csv").set_index("day")
    winner = None
    records = []
    for split in ("development", "validation", "test"):
        if split == "development":
            modes = list(CONFIG)
        else:
            modes = sorted({"stationary", winner})
        jobs = [
            (
                (split, day, 331000000 + 1000 * list(observed.index).index(day) + j, 18, 60),
                mode,
                True,
            )
            for day in archive()[split]
            for mode in modes
            for j in range(8)
        ]
        values = list(pool.map(simulate, jobs))
        for i in range(0, len(jobs), 8):
            case, mode, _ = jobs[i]
            row = aggregate(values[i : i + 8])
            records.append(
                dict(
                    split=split,
                    day=case[1],
                    mode=mode,
                    loss=discrepancy(row, observed.loc[case[1]]),
                    **row,
                )
            )
        df = pd.DataFrame(records)
        if split == "development":
            winner = df.groupby("mode").loss.mean().idxmin()
            df.to_csv(REPORT / "fit.csv", index=False)
            print("frozen", winner, flush=True)
    df.to_csv(REPORT / "weather.csv", index=False)
    print(df.groupby(["split", "mode"]).loss.mean())
    return winner


def run(workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        winner = calibrate(pool)
        jobs = [
            (c, m, False)
            for c in offers("test")
            if c[3:] == (18, 60)
            for m in sorted({"home", "nearest", "stationary", "diurnal", winner})
        ]
        df = pd.DataFrame(list(pool.map(simulate, jobs)))
    ref = (
        pd.read_csv(REPORT / "controls.csv")
        .query("split=='test' and arm=='auto' and condition=='18-60'")
        .set_index("seed")
    )
    for r in df.itertuples():
        if r.mode in ("home", "nearest", "stationary"):
            assert r.fingerprint == ref.loc[r.seed].fingerprint
        if r.mode == "stationary":
            assert r.seconds == ref.loc[r.seed].seconds and r.outcome == ref.loc[r.seed].outcome
    df.to_csv(REPORT / "destinations.csv", index=False)
    print(df.groupby(["mode", "destination"])[["completed", "reached", "reserve"]].sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    run(p.parse_args().workers)
