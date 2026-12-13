"""E and G. Causal first decision and shared simulator snapshots for all alternatives."""

import copy
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace

import numpy as np
import pandas as pd
import roll_study as study
from fc_train import OUT, REPORT, Planner, guides
from flight_eval import PANELS
from lift_tracker import LiftTracker
from overnight.audit import AuditedFlight

from soaring_rl.envs.speed_guidance import SpeedGuidance

SOURCES = ("verified/development", "verified/confirmation", "extension")
ACTIONS = ("normal", "leave", "orbit", "center")
RESPONSES = ("wait5", "wait15", "wait30", "partial")
FEATURES = ["height", "rate", "peak", "netto", "along", "cross", "distance", "remaining", "margin"]
ROOT = OUT / "forks"


def eligible(z):
    s = dict(zip(z["fields"], z["trace"].T, strict=True))
    yaw = np.unwrap(s["heading"])
    i = np.arange(26, len(yaw))
    valid = (
        (abs(yaw[i - 1] - yaw[i - 26]) > 4.8)
        & (s["indicated_alt"][i] > 850)
        & (s["remaining"][i] < 30000)
        & (s["waypoint_distance"][i] > 1600)
        & (z["planning"][i, 0] == 0)
        & (abs(s["bank"][i - 1]) > 20)
    )
    return int(i[valid][0]) if valid.any() else None


class Decision(Planner):
    choice = "normal"

    def apply(self, cmd, guided):
        base = super().apply(cmd, guided)
        if self.choice == "normal" or self.stop:
            return base
        e = self.unwrapped
        s = e.state
        tick = len(self.log) - 1 - self.start
        if tick < self.delay:
            return base
        if (
            guided
            or self.plan_speed
            or e.task.current_waypoint_idx != self.wp
            or e.pilot_altitude < 600
        ):
            self.stop = True
            return base
        wx, wy = e.sensed_wind(s.alt)
        if self.choice == "center":
            if tick >= 40:
                return base
            return self.tracker.command(s.x, s.y, s.heading, e.sensed_lift, wx, wy, base)
        if self.choice == "orbit" and self.depart is None:
            self.angle += self.direction * math.remainder(s.heading - self.prev, 2 * math.pi)
            self.prev = s.heading
            if self.angle < 2 * math.pi and tick < 36:
                return np.array([0.53 * self.direction, -0.35], np.float32)
            self.depart = tick
        if tick - self.depart >= 55:
            return base
        w = e.task.current_waypoint
        b = math.atan2(w.x - s.x, w.y - s.y)
        track = SpeedGuidance.track_command(
            s.heading, b, wx * math.cos(b) - wy * math.sin(b), 28, 24
        )
        return 0.5 * (base + track) if self.choice == "partial" else track


def branch(snapshot, model, key, expected):
    env, ctrl, obs = copy.deepcopy(snapshot)
    e = ctrl.unwrapped
    s = e.state
    ctrl.choice = key
    ctrl.start = len(ctrl.log)
    ctrl.prev = s.heading
    ctrl.direction = 1 if s.bank >= 0 else -1
    ctrl.angle = 0.0
    ctrl.stop = False
    ctrl.wp = e.task.current_waypoint_idx
    ctrl.delay = int(key[4:]) if key.startswith("wait") else 0
    ctrl.depart = None if key == "orbit" else ctrl.delay
    ctrl.tracker = LiftTracker()
    while True:
        act = model.predict(obs, deterministic=True)[0][0]
        ctrl.raw = act
        next_obs, _, done, trunc, info = env.step(act)
        if done or trunc:
            break
        obs[:, :-63] = obs[:, 63:]
        obs[:, -63:] = next_obs
    t = ctrl.trace
    if key == "normal":
        assert np.array_equal(t, expected), (len(t), len(expected))
    n = min(len(t), len(expected))
    changes = np.flatnonzero(np.any(t[:n, 12:14] != expected[:n, 12:14], axis=1))
    first = int(changes[0]) if len(changes) else -1
    assert first < 0 or first >= ctrl.delay
    a = info["audit"]
    return dict(
        action=key,
        first=first,
        turn_s=ctrl.depart if key == "orbit" else 0,
        outcome=a["outcome"],
        finish=int(a["outcome"] == "finished"),
        safe=a["safe"],
        seconds=a["seconds"],
        score_time=a["score_time"],
        minimum=a["min_alt"],
    ), t[:, :6]


def course(job):
    split, path = job
    dest = ROOT / (path.stem + ".json")
    if dest.exists():
        return json.loads(dest.read_text())
    with np.load(path) as z:
        tick = eligible(z)
        if tick is None:
            return []
        row = json.loads(str(z["row"]))
        trace = z["trace"]
        plan = z["planning"]
    seed = row["seed"]
    panel = "changing" if seed // 1000000 in (94, 96, 100) else "shifted"
    model, cfg, mode = study.policy("completion")
    args = SimpleNamespace(
        **dict(cfg, level=PANELS[panel][1][row["family"]], sky_profile=panel, speed_guidance=mode)
    )
    vec = study.run.make_vec(args, 1, None)
    g = next(guides(vec))
    ctrl = Decision(g, "route")
    g.env = ctrl
    raw = vec
    while hasattr(raw, "venv"):
        raw = raw.venv
    env = AuditedFlight(raw.envs[0], zero_reward=True)
    raw.envs[0] = env
    vec.seed(seed)
    obs = vec.reset()
    actions = ((trace[:, 10:12] - [0.0, 24.0]) / [60.0, 10.0]).astype("f")
    for act in actions[:tick]:
        ctrl.raw = act
        obs = vec.step(act[None])[0]
    assert env.fp == row["fingerprint"] and np.array_equal(ctrl.rows, trace[:tick])
    ctrl.rows = []
    ctrl.log = [(0, 0, 0, 0, 0, 0)] * tick
    e = g.unwrapped
    w = e.task.current_waypoint
    s = e.state
    b = math.atan2(w.x - s.x, w.y - s.y)
    wx, wy = e.sensed_wind(s.alt)
    features = [
        e.pilot_altitude,
        ctrl.release.rate,
        ctrl.release.peak,
        e.sensed_lift,
        wx * math.sin(b) + wy * math.cos(b),
        wx * math.cos(b) - wy * math.sin(b),
        trace[tick, 22],
        trace[tick, 23],
        plan[tick - 1, 1],
    ]
    results = []
    tracks = {}
    for key in ACTIONS + (RESPONSES if split == "extension" else ()):
        result, t = branch((env, ctrl, obs), model, key, trace[tick:])
        result.update(
            seed=seed,
            split=split,
            panel=panel,
            tick=tick,
            family=row["family"],
            **dict(zip(FEATURES, features, strict=True)),
        )
        results.append(result)
        tracks[key] = t
    vec.close()
    np.savez(ROOT / f"{seed}.npz", **tracks)
    dest.write_text(json.dumps(results))
    return results


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    work = [
        (split, path)
        for split in SOURCES
        for path in sorted((OUT.parent / "energy" / split).glob("*-completion-route.npz"))
    ]
    assert len(work) == 444
    rows = []
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]), initializer=study.B.one_thread) as pool:
        for j, f in enumerate(as_completed([pool.submit(course, job) for job in work]), 1):
            rows.extend(f.result())
            if j % 50 == 0:
                print(j, len(rows), flush=True)
    df = pd.DataFrame(rows).sort_values(["seed", "action"])
    df.to_csv(REPORT / "decisions.csv", index=False, float_format="%.9g")
    print(df.groupby(["split", "action"])[["finish", "safe", "score_time"]].mean())
