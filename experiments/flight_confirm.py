"""Independent confirmation of tracker benefit and its combination with adaptive bank."""

import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import roll_study as study
from flight_assist import AssistControl
from flight_eval import PANELS
from flight_train import OUT, REPORT, digest
from phase_bank import BankResponse

ARMS = ("original", "tracker", "hybrid")
BASES = {"changing": 94110000, "shifted": 95110000}


class Combined(AssistControl):
    def reset(self, **kwargs):
        self.response = BankResponse()
        return super().reset(**kwargs)

    def apply(self, cmd, guided):
        result = super().apply(cmd, guided)
        if self.arm != "hybrid":
            return result
        if guided or self.assist.elapsed:
            self.response.reset()
            return result
        e = self.unwrapped
        s, w = e.state, e.task.current_waypoint
        out = cmd.copy()
        out[0] = (
            self.response.target(
                float(cmd[0]) * 60,
                math.degrees(s.bank),
                e.sensed_lift,
                e.pilot_climb,
                math.hypot(w.x - s.x, w.y - s.y),
                e.task.current_waypoint_idx,
            )
            / 60
        )
        return out


def worker(panel, job):
    return study.flight(job, Combined, panel, PANELS[panel][1])


def main():
    m = study.manifest()
    for k in ("sky", "starts", "levels"):
        del m[k]
    for path in ("phase_bank.py", "flight_assist.py", "flight_confirm.py", "lift_tracker.py"):
        m["hashes"]["experiments/" + path] = digest(Path(__file__).with_name(path))
    m["agents"] = ["completion"]
    m["arms"] = ARMS
    m["panels"] = {
        p: dict(levels=PANELS[p][1], starts=study.launches(b, 10, PANELS[p][1]))
        for p, b in BASES.items()
    }
    frozen = json.dumps(m, indent=2)
    root = OUT / "confirm"
    root.mkdir(exist_ok=True)
    for path in (REPORT / "confirmation.json", root / "manifest.json"):
        if path.exists() and path.read_text() != frozen:
            raise ValueError("Frozen confirmation inputs changed")
        path.write_text(frozen)
    jobs = []
    for panel, plan in m["panels"].items():
        for i, (family, seed, n) in enumerate(plan["starts"]):
            for arm in ARMS:
                if not (root / f"{seed}-completion-{arm}.npz").exists():
                    jobs.append((panel, (family, seed, n, "completion", arm, root, i == 0)))
    with ProcessPoolExecutor(max_workers=22, initializer=study.B.one_thread) as pool:
        work = [pool.submit(worker, p, job) for p, job in jobs]
        for i, f in enumerate(as_completed(work), 1):
            f.result()
            if i % 30 == 0:
                print(i, len(work), flush=True)


if __name__ == "__main__":
    main()
