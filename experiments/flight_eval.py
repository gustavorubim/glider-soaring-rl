"""Frozen qualification of the parent and all paired PPO runs, with a deployment-only crossover."""

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import roll_study as study
from flight_train import ARMS, OUT, REPORT, SEEDS, digest
from phase_bank import PhaseControl
from phase_study import NORMAL
from stable_baselines3 import PPO

PANELS = {"changing": (88110000, NORMAL), "shifted": (89110000, study.LEVELS)}
CASES = [("completion", arm) for arm in ARMS] + [
    (f"{seed}-{training}", deployment)
    for seed in SEEDS
    for training, deployment in [
        ("original", "original"),
        ("original", "adaptive"),
        ("adaptive", "adaptive"),
    ]
]


def protocol():
    m = study.manifest()
    for k in ("levels", "arms", "agents", "sky", "starts"):
        del m[k]
    m["cases"] = CASES
    m["panels"] = {
        key: dict(levels=levels, starts=study.launches(base, 10, levels))
        for key, (base, levels) in PANELS.items()
    }
    for filename in ("flight_train.py", "flight_eval.py", "phase_bank.py"):
        path = Path(__file__).with_name(filename)
        m["hashes"][path.relative_to(study.ROOT).as_posix()] = digest(path)
    records = json.loads((REPORT / "training.json").read_text())
    assert len(records) == 6
    for r in records:
        spec = r["spec"]
        name = f"{spec['seed']}-{spec['arm']}"
        model = OUT / name / "model.zip"
        assert digest(model) == r["sha256"]
        assert spec["parent"] == digest(study.profile("completion")[0])
        m["hashes"][model.relative_to(study.ROOT).as_posix()] = r["sha256"]
    assert all(
        (OUT / name / "model.zip").relative_to(study.ROOT).as_posix() in m["hashes"]
        for name, _ in CASES
        if name != "completion"
    )
    return m


@lru_cache
def load(name):
    parent, cfg, mode = study.policy("completion")
    if name == "completion":
        return parent, cfg, mode
    return PPO.load(OUT / name / "model.zip", device="cpu"), cfg, mode


def worker(sky, job):
    return study.flight(job, PhaseControl, sky, PANELS[sky][1], load)


def main():
    protocol_data = protocol()
    frozen = json.dumps(protocol_data, indent=2)
    dest = OUT / "manifest.json"
    if dest.exists() and dest.read_text() != frozen:
        raise ValueError("Study inputs changed")
    dest.write_text(frozen)
    (REPORT / "manifest.json").write_text(frozen)
    queue, seen = [], {}

    def check(row, job):
        family, seed, n, name, arm, _, _ = job
        assert (row["seed"], row["agent"], row["arm"], row["family"]) == (seed, name, arm, family)
        assert seen.setdefault(seed, row["fingerprint"]) == row["fingerprint"]

    for sky, panel in protocol_data["panels"].items():
        out = OUT / sky
        out.mkdir(exist_ok=True)
        for i, (family, seed, n) in enumerate(panel["starts"]):
            for name, arm in CASES:
                job = (family, seed, n, name, arm, out, i == 0)
                file = out / f"{seed}-{name}-{arm}.npz"
                if file.exists():
                    with np.load(file) as data:
                        check(json.loads(str(data["row"])), job)
                else:
                    queue.append((sky, job))
    print(len(queue), "flights queued", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=20, initializer=study.B.one_thread) as pool:
        work = {pool.submit(worker, sky, job): job for sky, job in queue}
        for i, f in enumerate(as_completed(work), 1):
            check(f.result(), work[f])
            if i % 60 == 0 or i == len(queue) or i == 1:
                print(i, len(queue), round(time.perf_counter() - t0, 1), flush=True)
    assert len(seen) == 120


if __name__ == "__main__":
    main()
