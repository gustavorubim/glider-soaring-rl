"""Six-minute isolated approaches with matched fading, sustained and final-glide scenarios."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import roll_study as study
from energy_control import Planner
from energy_study import OUT, REPORT
from flight_drills import Encounter
from flight_train import guides
from overnight.audit import fingerprint
from roll_analysis import turning_seconds

# Starting height, first leg, final strength. All flights begin at 2.4 m/s nominal peak.
CASES = {
    "steady": (1100, 35000, 2.4),
    "fade": (1100, 35000, 0.95),
    "low": (800, 35000, 0.95),
    "marginal": (1125, 13500, 2.4),
    "ample": (1500, 9500, 2.4),
}


class Weather(Encounter):
    def step(self, action):
        e = self.unwrapped
        e._mean_strength[:] = 2.4 + (self.final - 2.4) * min(1, max(0, (e.time - 100) / 60))
        return super().step(action)


def metrics(s, alt):
    yaw = np.unwrap(np.r_[0.0, s["heading"]])
    energy = s["alt"] - alt + (s["speed"] ** 2 - 625) / 19.62
    captures = (
        np.flatnonzero((energy[29:120] >= 30) & (abs(yaw[30:121] - yaw[:91]) >= np.radians(270)))
        + 30
    )
    outbound = (abs(np.angle(np.exp(1j * yaw[1:]))) < np.radians(20)) & (abs(s["bank"]) < 15)
    aligned = np.flatnonzero(np.convolve(outbound.astype(int), np.ones(10), mode="valid") == 10)
    exits = aligned[aligned >= captures[0]] if len(captures) else []
    return dict(
        capture=int(len(captures) > 0),
        aligned=int(len(aligned) > 0),
        exit_after_capture=int(len(exits) > 0),
        exit_s=exits[0] if len(exits) else None,
        circ_s=turning_seconds(np.diff(yaw), 35),
        task_y=s["y"][-1],
        gain=energy[-1],
        low_s=int((s["alt"] < 300).sum()),
        guidance_s=int(s["guided"].sum()),
    )


def run(job):
    scenario, seed, offset, wind = job
    alt, leg, last = CASES[scenario]

    def sampler(rng):
        return dict(
            turnpoints=[(0.0, leg)],
            thermal_density=1e-6,
            wind_speed=wind,
            thermal_radius=180,
            max_time=10800.0,
            thermal_drift=True,
            lift_sensor="vario",
            wind_sensor="estimate",
        )

    model, cfg, mode = study.policy("completion")
    args = SimpleNamespace(
        **dict(
            cfg,
            level="night:ordinary",
            sky_profile="shifted",
            speed_guidance=mode,
            mission_objective="off",
        )
    )
    rows = []
    arms = ("hybrid", "leave") if leg == 35000 else ("hybrid", "leave", "route", "both")
    for arm in arms:
        vec = study.run.make_vec(args, 1, None)
        guide = next(guides(vec))
        e = guide.unwrapped
        e.task_sampler = sampler
        fixture = Weather(guide.env)
        fixture.height, fixture.radius, fixture.offset, fixture.final = alt, 180, offset, last
        guide.env = fixture
        log = Planner(guide, arm)
        guide.env = log
        try:
            vec.seed(seed)
            obs = vec.reset()
            fp = fingerprint(e)
            assert not rows or fp == rows[0]["fingerprint"]
            for _ in range(360):
                act = model.predict(obs, deterministic=True)[0]
                log.raw = act[0]
                obs, _, done, _ = vec.step(act)
                assert not done[0]
            s = dict(zip(study.FIELDS, np.asarray(log.rows).T, strict=True))
            tags = np.asarray([row[0] for row in log.log], int)
            np.savez(OUT / "drills" / f"{scenario}-{seed}-{arm}.npz", **s, modes=tags)
            rows.append(
                dict(
                    scenario=scenario,
                    seed=seed,
                    offset=offset,
                    wind=wind,
                    arm=arm,
                    fingerprint=fp,
                    exit_cmd_s=int((tags == 3).sum()),
                    plan_s=int((tags == 4).sum()),
                    **metrics(s, alt),
                )
            )
        finally:
            guide.env = fixture
            vec.close()
    return rows


def main():
    (OUT / "drills").mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    jobs = [
        (scenario, 98110000 + i, off, wind)
        for scenario in CASES
        for i, (off, wind) in enumerate(product([-60, 0, 60], [0, 2] * 4))
    ]
    with ProcessPoolExecutor(max_workers=3, initializer=study.B.one_thread) as pool:
        df = pd.DataFrame([row for rows in pool.map(run, jobs) for row in rows])
    assert len(df) == 336 and df.groupby(["scenario", "arm"]).size().eq(24).all()
    for seed, g in df.groupby("seed"):
        for arm in ("hybrid", "leave"):
            files = [OUT / "drills" / f"{case}-{seed}-{arm}.npz" for case in ("steady", "fade")]
            with np.load(files[0]) as a, np.load(files[1]) as b:
                assert all(np.array_equal(a[k][:100], b[k][:100]) for k in a.files)
    df.to_csv(REPORT / "drills.csv", index=False)
    summary = df.groupby(["scenario", "arm"]).agg(
        starts=("seed", "size"),
        captures=("capture", "sum"),
        departures=("exit_after_capture", "sum"),
        median_exit=("exit_s", "median"),
        exit_commands=("exit_cmd_s", lambda v: (v > 0).sum()),
        plan_commands=("plan_s", lambda v: (v > 0).sum()),
        circling=("circ_s", "mean"),
        progress=("task_y", "mean"),
        gain=("gain", "mean"),
        guidance_s=("guidance_s", "mean"),
        low_s=("low_s", "mean"),
    )
    summary.to_csv(REPORT / "drill-summary.csv")
    print(summary.round(1).to_string())


if __name__ == "__main__":
    main()
