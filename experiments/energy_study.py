"""Matched energy departure and planning ablation, with disjoint confirmation."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import roll_study as study
from energy_control import ARMS, Planner
from flight_confirm import BASES, Combined
from flight_eval import PANELS
from flight_train import OUT as PREV
from flight_train import REPORT as PRIOR
from flight_train import digest

OUT = study.ROOT / "experiments/results/energy"
REPORT = study.ROOT / "docs/energy"
SETS = {"development": BASES, "confirmation": {"changing": 96110000, "shifted": 97110000}}


def protocol():
    m = study.manifest()
    for k in ("starts", "sky", "levels"):
        del m[k]
    for f in (
        "energy_study",
        "energy_control",
        "flight_assist",
        "flight_confirm",
        "lift_tracker",
        "phase_bank",
    ):
        file = Path(__file__).with_name(f + ".py")
        m["hashes"][file.relative_to(study.ROOT).as_posix()] = digest(file)
    m["arms"] = ARMS
    m["agents"] = ["completion"]
    m["sets"] = {
        stage: {
            p: dict(levels=PANELS[p][1], starts=study.launches(base, 10, PANELS[p][1]))
            for p, base in bases.items()
        }
        for stage, bases in SETS.items()
    }
    m["decision"] = (
        "Rank by development mean deadline fraction. Require replicated reductions in paired "
        "time and heading-based circling, and lower paired 95% bounds > -0.02 for finish and reserve "
        "in each confirmation panel. Review reversals, family regressions and landouts."
    )
    return json.loads(json.dumps(m))


def worker(stage, panel, job):
    control = Combined if job[4] == "hybrid" else Planner
    r = study.flight(job, control, panel, PANELS[panel][1])
    return stage, panel, r


def file_for(stage, seed, arm):
    name = f"{seed}-completion-{arm}.npz"
    file = OUT / stage / name
    if stage == "development" and arm == "hybrid" and not file.exists():
        return PREV / "confirm" / name
    return file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=22)
    p.add_argument("--rebuild", action="store_true", help="Ignore earlier Hybrid study archives")
    args = p.parse_args()
    m = protocol()
    reuse = not args.rebuild and (PREV / "confirm" / "manifest.json").exists()
    if reuse:
        old = json.loads((PRIOR / "confirmation.json").read_text())
        assert old == json.loads((PREV / "confirm" / "manifest.json").read_text())
        assert old["runtime"] == m["runtime"] and old["panels"] == m["sets"]["development"]
        for k, h in old["hashes"].items():
            if k != "experiments/roll_study.py":
                assert m["hashes"][k] == h, k
    REPORT.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    for path in [OUT / "manifest.json", REPORT / "manifest.json"]:
        if path.exists() and json.loads(path.read_text()) != m:
            raise ValueError("Study inputs changed")
        path.write_text(json.dumps(m, indent=2))
    seen = {}

    def check(row, job):
        family, seed, n, name, arm, _, _ = job
        assert (row["seed"], row["family"], row["agent"], row["arm"], row["n_points"]) == (
            seed,
            family,
            name,
            arm,
            n + 2,
        )
        assert seen.setdefault(seed, row["fingerprint"]) == row["fingerprint"]

    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=study.B.one_thread) as pool:
        for stage, plans in m["sets"].items():
            dest = OUT / stage
            dest.mkdir(exist_ok=True)
            work = {}
            for panel, plan in plans.items():
                for i, (family, seed, n) in enumerate(plan["starts"]):
                    for arm in ARMS:
                        f = file_for(stage, seed, arm)
                        job = (family, seed, n, "completion", arm, dest, False)
                        if f.exists() and (f.parent == dest or (reuse and i > 0)):
                            with np.load(f) as z:
                                check(json.loads(str(z["row"])), job)
                        else:
                            work[pool.submit(worker, stage, panel, job)] = job
            print(stage, len(work), "queued", flush=True)
            for i, f in enumerate(as_completed(work), 1):
                _, panel, row = f.result()
                check(row, work[f])
                if reuse and stage == "development" and row["arm"] == "hybrid":
                    name = f"{row['seed']}-completion-hybrid.npz"
                    if (PREV / "confirm" / name).exists():
                        with np.load(PREV / "confirm" / name) as a, np.load(dest / name) as b:
                            assert all(np.array_equal(a[k], b[k]) for k in a.files)
                if i % 50 == 0 or i == len(work):
                    print(stage, i, len(work), round(time.perf_counter() - t, 1), flush=True)
    assert len(seen) == 240


if __name__ == "__main__":
    main()
