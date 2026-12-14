"""Matched post-study sensitivity checks. No training, selection or policy changes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from full_pilot_bench import PACKAGE, Planner, digest, simulate, study
from overnight.audit import fingerprint

from soaring_rl.envs.task_generator import build_task

OUT = study.ROOT / "experiments/results/feasibility"
REPORT = study.ROOT / "docs/feasibility"
SCORES = REPORT.parent / "predictive/test.csv"
CASES = ("short", "wide", "short_wide", "route")


def modify(e, case):
    # Per-instance hook before the pilot adapter constructs its first reading.
    reset = e.reset

    def paired_reset(**kwargs):
        obs, info = reset(**kwargs)
        # VecEnv automatically resets the completed flight with no seed.
        if kwargs.get("seed") is None:
            return obs, info
        assert fingerprint(e) == case["fingerprint"]
        variant = case["variant"]
        if "short" in variant:
            pts = [(0.6 * w.x, 0.6 * w.y) for w in e.task.waypoints[1:-1]]
            e.task = build_task(pts)
            e.max_time = max(7200.0, e.task.total_distance * 3.6 / 25)
            e.task_meta.update(total_km=e.task.total_distance / 1000, max_time=e.max_time)
            e._cached_nav_info = None
            e._prev_dist_to_wp = e.task.get_nav_info(e.state.x, e.state.y)["dist_to_wp"]
            e._prev_remaining_distance = e.task.remaining_distance
            e._prev_potential = e._potential(e.task.distance_to_go(e.state.x, e.state.y))
        if "wide" in variant:
            # Perturb only the radii used by the lift kernel. Leave all cloud cues untouched.
            e.thermals._thermal_radius *= 1.5
        assert (
            e.min_altitude == 150
            and abs(e.task.total_distance / 1000 - case["km"] * (0.6 if "short" in variant else 1))
            < 1e-6
        )
        return e._get_observation(), e._get_info()

    e.reset = paired_reset


def worker(case):
    arm, sky, level, seed = [case[k] for k in ("variant", "panel", "level", "seed")]
    path = OUT / f"{arm}-{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    if arm == "route":
        r = study.flight(
            (case["condition"], seed, case["n_points"] - 2, "completion", "route", OUT, False),
            Planner,
            sky,
            {case["condition"]: level},
        )
        assert r["fingerprint"] == case["fingerprint"]
        for k in ("family", "arm", "agent", "seed"):
            del r[k]
    else:

        def attach(audit):
            modify(audit.unwrapped, case)
            return audit

        r = simulate("autonomous", level, sky, seed, observer=attach)
        assert r["fingerprint"] != case["fingerprint"]
    assert r["energy_error"] < 1e-6 and abs(r["start_alt"] - case["start_alt"]) < 1e-6
    row = dict(
        variant=arm,
        panel=sky,
        condition=case["condition"],
        seed=seed,
        original=case["fingerprint"],
        **r,
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row))
    tmp.replace(path)
    return row


def main(workers):
    OUT.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    lock = study.manifest()["hashes"]
    for f in [
        SCORES,
        PACKAGE / "model.zip",
        *study.profile("completion")[:2],
        Path(__file__),
        *[
            Path(__file__).with_name(n + ".py")
            for n in (
                "full_pilot_bench",
                "pilot_panel",
                "pilot_inputs",
                "autonomous",
                "energy_control",
            )
        ],
    ]:
        lock[f.relative_to(study.ROOT).as_posix()] = digest(f)
    saved = json.loads((SCORES.parent / "selection.json").read_text())
    assert saved["weights"]["baseline"] == digest(PACKAGE / "model.zip")
    tag = OUT / "lock.json"
    if tag.exists():
        assert json.loads(tag.read_text()) == lock
    tag.write_text(json.dumps(lock, indent=2))
    base = pd.read_csv(SCORES).query("arm=='baseline'")
    assert len(base) == base.seed.nunique() == 120
    jobs = [dict(r, variant=v) for r in base.to_dict("records") for v in CASES]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for fut in as_completed([pool.submit(worker, j) for j in jobs]):
            rows.append(fut.result())
            if len(rows) % 60 == 0:
                print(len(rows), flush=True)
    df = pd.DataFrame(rows).sort_values(["seed", "variant"])
    assert len(df) == 480 and df.groupby("seed").original.nunique().eq(1).all()
    df.to_csv(REPORT / "matched.csv", index=False)
    (REPORT / "inputs.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(pd.crosstab(df.variant, df.outcome))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=20)
    main(parser.parse_args().workers)
