"""Exploratory low-altitude centering assist with a fixed time budget and release checks."""

import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import roll_study as study
from flight_eval import PANELS
from flight_train import OUT, REPORT, digest
from lift_tracker import LiftTracker

EXTRA = {"narrow": "test:width_100m"}


class Assist:
    def __init__(self):
        self.tracker = LiftTracker()
        self.elapsed = self.cooldown = 0
        self.start_energy = 0.0

    def release(self):
        self.tracker = LiftTracker()
        self.cooldown = 45
        self.elapsed = 0

    def act(self, cmd, guided, x, y, heading, netto, wx, wy, alt, speed, distance):
        if self.cooldown:
            self.cooldown -= 1
        energy = alt + speed**2 / 19.62
        stale = self.elapsed >= 40 and energy < self.start_energy + 5
        if guided or distance < 800 or alt >= 1150 or self.elapsed >= 150 or stale:
            if self.elapsed:
                self.release()
            else:
                self.tracker = LiftTracker()
            return cmd
        if not self.elapsed and (self.cooldown or alt >= 900):
            self.tracker = LiftTracker()
            return cmd
        out = self.tracker.command(x, y, heading, netto, wx, wy, cmd)
        if self.tracker.target is not None:
            if not self.elapsed:
                self.start_energy = energy
            self.elapsed += 1
        elif self.elapsed:
            self.release()
        return out


class AssistControl(study.Control):
    def reset(self, **kwargs):
        self.assist = Assist()
        return super().reset(**kwargs)

    def apply(self, cmd, guided):
        if self.arm == "original":
            return cmd
        e = self.unwrapped
        s = e.state
        w = e.task.current_waypoint
        return self.assist.act(
            cmd,
            guided,
            s.x,
            s.y,
            s.heading,
            e.sensed_lift,
            *e.sensed_wind(s.alt),
            e.pilot_altitude,
            s.airspeed,
            math.hypot(w.x - s.x, w.y - s.y),
        )


def verify(file):
    with np.load(file) as data:
        s = dict(zip(data["fields"], data["trace"].T, strict=True))
        init = data["initial"]
        x, y, _, _, speed, h = init
        assist = Assist()
        active = []
        for i, req in enumerate(s["requested_bank"]):
            guided = bool(s["guided"][i])
            command = np.array([req / 60, (s["requested_speed"][i] - 24) / 10])
            result = assist.act(
                command,
                guided,
                x,
                y,
                h,
                s["netto"][i],
                s["wx"][i],
                s["wy"][i],
                s["indicated_alt"][i],
                speed,
                s["waypoint_distance"][i],
            )
            active.append(assist.elapsed > 0)
            if not guided:
                assert abs(result[0] * 60 - s["bank_target"][i]) < 1e-5
                assert abs(24 + 10 * result[1] - s["speed_target"][i]) < 1e-5
            else:
                assert not active[-1]
            x, y, h, speed = (s[k][i] for k in ("x", "y", "heading", "speed"))
        return np.array(active)


def worker(panel, job):
    return study.flight(
        job,
        AssistControl,
        "shifted" if panel == "extra" else panel,
        EXTRA if panel == "extra" else PANELS[panel][1],
    )


def main():
    plans = json.loads((REPORT / "manifest.json").read_text())["panels"]
    plans["extra"] = dict(starts=study.launches(93110000, 40, EXTRA), levels=EXTRA)
    inputs = {
        file: digest(Path(__file__).with_name(file))
        for file in ("flight_assist.py", "lift_tracker.py", "roll_study.py")
    }
    frozen = json.dumps(dict(inputs=inputs, panels=plans), indent=2)
    path = REPORT / "assist.json"
    if path.exists():
        assert path.read_text() == frozen
    path.write_text(frozen)
    queue = []
    for panel, plan in plans.items():
        out = OUT / panel
        out.mkdir(parents=True, exist_ok=True)
        for i, (family, seed, n) in enumerate(plan["starts"]):
            for arm in ["original", "tracker"] if panel == "extra" else ["tracker"]:
                if not (out / f"{seed}-completion-{arm}.npz").exists():
                    queue.append((panel, (family, seed, n, "completion", arm, out, i == 0)))
    with ProcessPoolExecutor(max_workers=5, initializer=study.B.one_thread) as pool:
        tasks = [pool.submit(worker, p, j) for p, j in queue]
        for i, f in enumerate(as_completed(tasks), 1):
            f.result()
            if i % 20 == 0:
                print(i, len(tasks), flush=True)


if __name__ == "__main__":
    main()
