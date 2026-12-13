"""Frozen three-way controller qualification plus a light-filter development control."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import roll_study as study
from phase_bank import PhaseControl

ROOT = study.ROOT
OUT = ROOT / "experiments/results/phase-bank"
REPORT = ROOT / "docs/phase-bank"
ARMS = ("original", "filter", "adaptive")
NORMAL = dict(
    ordinary="night:ordinary",
    sparse="night:sparse",
    wind="night:wind",
    easy="night:easy",
    many="night:many",
    long="night:long",
)
PANELS = {
    "development": (study.BASE, 20, study.LEVELS, "shifted"),
    "changing": (84110000, 10, NORMAL, "changing"),
    "shifted": (85110000, 10, study.LEVELS, "shifted"),
}


def protocol():
    m = study.manifest()
    for f in [Path(__file__), Path(__file__).with_name("phase_bank.py")]:
        m["hashes"][f.relative_to(ROOT).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    for k in ("levels", "starts", "arms", "sky"):
        del m[k]
    m["panels"] = {}
    seeds = set()
    for panel, (base, n, levels, sky) in PANELS.items():
        starts = study.launches(base, n, levels)
        for _, seed, _ in starts:
            assert seed not in seeds
            seeds.add(seed)
        m["panels"][panel] = dict(
            starts=starts,
            levels=levels,
            sky=sky,
            arms=ARMS + ("light",) if panel == "development" else ARMS,
        )
    return m


def rawfile(panel, seed, name, arm):
    fname = f"{seed}-{name}-{arm}.npz"
    fresh = OUT / panel / fname
    if panel == "development" and arm in ARMS[:2] and not fresh.exists():
        return study.OUT / fname
    return fresh


def worker(panel, job):
    _, _, levels, sky = PANELS[panel]
    return study.flight(job, PhaseControl, sky, levels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=22)
    parser.add_argument("--panel", choices=[*PANELS, "all"], default="all")
    parser.add_argument("--rerun-controls", action="store_true")
    a = parser.parse_args()
    m = protocol()
    old = json.loads((ROOT / "docs/roll-study/manifest.json").read_text())
    if not a.rerun_controls and study.OUT.exists():
        assert old == json.loads((study.OUT / "manifest.json").read_text())
        assert old["runtime"] == m["runtime"]
        assert old["starts"] == [list(x) for x in m["panels"]["development"]["starts"]]
        for k, v in old["hashes"].items():
            if k != "experiments/roll_study.py":
                assert m["hashes"][k] == v, k
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "manifest.json"
    frozen = json.dumps(m, indent=2)
    if dest.exists() and dest.read_text() != frozen:
        raise ValueError("Frozen inputs changed")
    dest.write_text(frozen)
    queue = []
    seen = {}

    def check(row, seed, agent, arm):
        assert (row["seed"], row["agent"], row["arm"]) == (seed, agent, arm)
        assert seen.setdefault(seed, row["fingerprint"]) == row["fingerprint"]

    for panel, plan in m["panels"].items():
        if a.panel not in ("all", panel):
            continue
        out = OUT / panel
        out.mkdir(exist_ok=True)
        for i, (family, seed, n) in enumerate(plan["starts"]):
            for agent in m["agents"]:
                for arm in plan["arms"]:
                    f = rawfile(panel, seed, agent, arm)
                    # Recompute the first pair for both pilots to verify the new runner.
                    if f.exists() and (f.parent == out or (i > 0 and not a.rerun_controls)):
                        with np.load(f) as data:
                            check(json.loads(str(data["row"])), seed, agent, arm)
                        continue
                    queue.append((panel, (family, seed, n, agent, arm, out, i == 0)))
    print(len(queue), "flights queued", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=study.B.one_thread) as pool:
        work = {pool.submit(worker, p, j): (p, j) for p, j in queue}
        for i, f in enumerate(as_completed(work), 1):
            panel, job = work[f]
            _, seed, _, name, arm, out, _ = job
            check(f.result(), seed, name, arm)
            if panel == "development" and arm in ARMS[:2] and not a.rerun_controls:
                file = f"{seed}-{name}-{arm}.npz"
                if (study.OUT / file).exists():
                    with np.load(out / file) as new, np.load(study.OUT / file) as prev:
                        assert all(np.array_equal(new[k], prev[k]) for k in new.files)
            if i % 30 == 0 or i == len(queue) or i == 1:
                print(f"{i}/{len(work)} {panel} {time.perf_counter() - start:.1f}s", flush=True)
    print("Matched", len(seen), "unique starts", flush=True)


if __name__ == "__main__":
    main()
