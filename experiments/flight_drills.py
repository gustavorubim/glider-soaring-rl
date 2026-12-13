"""Separate course context and physical feasibility with controlled lift encounters."""

import csv
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from types import SimpleNamespace

import numpy as np
import roll_study as study
from flight_eval import CASES, load
from flight_train import OUT, REPORT, SEEDS, guides
from lift_tracker import LiftTracker, circle_command
from overnight.audit import fingerprint
from phase_bank import PhaseControl
from phase_drills import SingleCore
from roll_analysis import turning_seconds


class Encounter(SingleCore):
    blank = False

    def reset(self, **kwargs):
        _, info = super().reset(**kwargs)
        e = self.unwrapped
        e.state.alt = e._baro = e._sensed_alt = self.height
        # Match initial vertical lift factor at both starting heights, with identical drift.
        e.thermals._thermal_top_alt[:] = self.height * 2.75
        if self.blank:
            e._mean_strength[:] = 0
            e._age_thermals(0)
        e._cached_nav_info = None
        e._prev_potential = e._potential(e.task.distance_to_go(0, 0))
        e._prev_height = self.height - e.min_altitude
        return e._get_observation(), info

    def step(self, action):
        # Persistent lift, unlike the timed disappearance study.
        return self.env.step(action)


def reference(e, direction, orbit):
    """Diagnostic with privileged core location. Never used to train or score the PPO pilots."""
    s = e.state
    dx, dy = (
        e.thermals._thermal_x[0] + e._drift_off[0] - s.x,
        e.thermals._thermal_y[0] + e._drift_off[1] - s.y,
    )
    return circle_command(dx, dy, s.heading, direction, orbit)


def measures(s, height):
    energy = s["alt"] + s["speed"] ** 2 / (2 * 9.81) - (height + 25**2 / (2 * 9.81))
    heading = np.unwrap(np.r_[0.0, s["heading"]])
    yaw = np.abs(heading[30:121] - heading[:91])
    captures = np.flatnonzero((energy[29:120] >= 30) & (yaw >= np.radians(270))) + 30
    aligned = (np.abs(np.angle(np.exp(1j * heading[1:]))) < math.radians(20)) & (
        abs(s["bank"]) < 15
    )
    aligned10 = np.flatnonzero(np.convolve(aligned.astype(int), np.ones(10), mode="valid") == 10)
    leave = aligned10[aligned10 >= captures[0]] if len(captures) else []
    return dict(
        capture=int(len(captures) > 0),
        energy120=energy[119],
        circle=turning_seconds(np.diff(heading), 35),
        guided=int(s["guided"].sum()),
        progress=s["y"][-1],
        aligned_end=int(aligned[-10:].all()),
        exit_after_capture=int(len(leave) > 0),
        turning_last60=turning_seconds(np.diff(heading)[-60:], 35),
    )


def run(job):
    test, seed, offset, wind, radius, leg, height = job
    blank = radius == 0
    if blank:
        radius = 100

    def sampler(rng):
        return dict(
            turnpoints=[(0.0, leg)],
            thermal_density=1e-6,
            wind_speed=wind,
            thermal_radius=radius,
            max_time=10800.0,
            thermal_drift=True,
            lift_sensor="vario",
            wind_sensor="estimate",
        )

    cases = (
        CASES
        if test == "context"
        else [("oracle", str(r)) for r in (45, 55, 65)]
        + [("completion", "original"), ("completion", "adaptive")]
    )
    if test == "tracking":
        cases = [
            ("completion", "original"),
            ("completion", "adaptive"),
            ("completion", "tracker"),
        ] + [(f"{seed}-adaptive", "adaptive") for seed in SEEDS]
    rows = []
    for name, arm in cases:
        model, cfg, mode = load(name if name != "oracle" else "completion")
        args = SimpleNamespace(
            **dict(
                cfg,
                level="night:ordinary",
                sky_profile="shifted",
                speed_guidance=mode,
                mission_objective="off",
            )
        )
        vec = study.run.make_vec(args, 1, None)
        guide = next(guides(vec))
        e = guide.unwrapped
        e.task_sampler = sampler
        fixture = Encounter(guide.env)
        fixture.radius, fixture.offset, fixture.height = radius, offset, height
        fixture.blank = blank
        guide.env = fixture
        log = PhaseControl(guide, "original" if name == "oracle" or arm == "tracker" else arm)
        tracker = LiftTracker()
        guide.env = log
        try:
            vec.seed(seed)
            obs = vec.reset()
            fp = fingerprint(e)
            assert not rows or rows[0]["fingerprint"] == fp
            for _ in range(180):
                act = (
                    reference(e, 1 if offset >= 0 else -1, int(arm))[None, :]
                    if name == "oracle"
                    else model.predict(obs, deterministic=True)[0]
                )
                if arm == "tracker":
                    state = e.state
                    act = tracker.command(
                        state.x,
                        state.y,
                        state.heading,
                        e.sensed_lift,
                        *e.sensed_wind(e.pilot_altitude),
                        act[0],
                    )[None, :]
                log.raw = act[0]
                obs, _, done, _ = vec.step(act)
                assert not done[0]
            s = dict(zip(study.FIELDS, np.array(log.rows).T, strict=True))
            assert e.task.started and e.time == 180
            if test != "context":
                assert not s["guided"].any()
            if test == "tracking":
                if blank:
                    assert not s["lift"].any()
                np.savez(
                    OUT / "tracking" / f"{seed}-{0 if blank else radius}-{name}-{arm}.npz", **s
                )
            rows.append(
                dict(
                    seed=seed,
                    offset=offset,
                    wind=wind,
                    radius=0 if blank else radius,
                    leg=leg,
                    height=height,
                    agent=name,
                    arm=arm,
                    fingerprint=fp,
                    **(dict(engagements=tracker.starts) if test == "tracking" else {}),
                    **measures(s, height),
                )
            )
        finally:
            guide.env = fixture
            vec.close()
    return rows


def main():
    approaches = list(product([-60, -30, 0, 30, 60], [0, 2] * 4))
    physics = [
        ("physics", 90110000 + i, off, w, r, 35000, 800)
        for r in (100, 120, 140)
        for i, (off, w) in enumerate(approaches)
    ]
    context = [
        ("context", 91110000 + i, off, w, 180, leg, h)
        for leg, h in product([9500, 35000], [800, 1500])
        for i, (off, w) in enumerate(product([-60, 0, 60], [0, 2] * 4))
    ]
    with ProcessPoolExecutor(max_workers=4, initializer=study.B.one_thread) as pool:
        for key, batch in [("physics", physics), ("context", context)]:
            rows = [r for group in pool.map(run, batch) for r in group]
            with (REPORT / f"{key}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            print(key, len(rows), flush=True)


if __name__ == "__main__":
    main()
