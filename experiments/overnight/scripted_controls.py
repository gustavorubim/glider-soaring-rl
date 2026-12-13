"""Fly the original scripted pilot with cockpit instruments, with and without climbing turns."""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--panel", choices=("rank", "core", "general"), required=True)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    root, engine = a.root.resolve(), a.engine.resolve()
    # Match the canonical assessor and aircraft used by the learned pilots.
    sys.path[:0] = [str(engine / "experiments"), str(engine), str(Path(__file__).resolve().parent)]
    import run
    from lab import measure, paired, read_rows, save
    from pretrain_demos import ThermalPilot

    from overnight.audit import AuditedFlight
    from overnight.panels import cases

    if a.panel != "rank":
        while not (root / "locked.json").exists():
            if not a.wait:
                raise ValueError("locked policy required for held-out comparisons")
            if (root / "STOP").exists():
                return
            time.sleep(30)
    state = json.loads((root / "state.json").read_text())
    cap = state["registry"]["cap"]
    cfg = json.loads(Path(cap["config"]).read_text())
    torch.set_num_threads(1)
    dest = root / "scripted-pilots" / a.panel
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for role in ("thermal", "direct"):
        groups = {}
        for cond, level, sky, seed in cases(a.panel):
            groups.setdefault((cond, level, sky), []).append(seed)
        for (cond, level, sky), seeds in groups.items():
            opts = SimpleNamespace(
                **{**cfg, "level": level, "sky_profile": sky, "speed_guidance": "route"}
            )
            vec = run.make_vec(opts, 1, None)
            raw = vec
            while hasattr(raw, "venv"):
                raw = raw.venv
            audit = AuditedFlight(raw.envs[0], zero_reward=True)
            raw.envs[0] = audit
            e = audit.unwrapped
            try:
                for seed in seeds:
                    vec.seed(seed)
                    vec.reset()
                    pilot = ThermalPilot(lift_on=0.8 if role == "thermal" else math.inf)
                    while True:
                        state = e.state
                        signals = SimpleNamespace(
                            state=SimpleNamespace(
                                x=state.x,
                                y=state.y,
                                heading=state.heading,
                                alt=e.pilot_altitude,
                                vz=e.pilot_climb,
                            ),
                            task=e.task,
                            sensed_lift=e.sensed_lift,
                        )
                        _, _, done, (info,) = vec.step(pilot.act(signals)[None])
                        if done[0]:
                            break
                    rows.append(dict(role=role, condition=cond, seed=str(seed), **info["audit"]))
            finally:
                vec.close()
            print(role, cond, "completed", len(seeds), flush=True)
    with (dest / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if a.panel == "rank":
        ref = read_rows(root / "bench/rank/cap.csv")
    else:
        expected = len(cases(a.panel))
        while True:
            ref = []
            for meta in sorted((root / "bench").glob(a.panel + "-*/cap.json")):
                if not json.loads(meta.read_text())["identity"].get("neutral"):
                    ref.extend(read_rows(meta.with_suffix(".csv")))
            if len(ref) >= expected:
                break
            if not a.wait:
                raise RuntimeError("waiting for reference flight records")
            if (root / "STOP").exists():
                return
            time.sleep(20)
    report = {}
    for role in ("direct", "thermal"):
        subset = [r for r in rows if r["role"] == role]
        report[role] = dict(**measure(subset), vs_capped=paired(ref, subset))
    save(dest / "scores.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
