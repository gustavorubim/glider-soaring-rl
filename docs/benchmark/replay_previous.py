"""Replay PR 18's native aircraft on the release machine and retain terminal evidence."""

import argparse
import csv
import hashlib
import importlib.util
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

REVISION = "f355d93a17fe4b746d575c426229b8572acd8fa2"
ROOT = Path(__file__).resolve().parents[2]


def replay(args):
    engine, group = args
    panel, label, seeds = group
    sys.path[:0] = [str(engine / "experiments"), str(engine)]
    import gymnasium as gym
    import run
    import torch
    from speed_eval import FlightMetrics
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location(
        "score_audit", ROOT / "experiments/overnight/audit.py"
    )
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    folder = engine / "models/cloud_map_agent_fs8"
    model = PPO.load(folder / "model.zip", device="cpu")
    cfg = json.loads((folder / "config.json").read_text())
    cfg.update(level=f"test:{label}", eval_level=None, speed_guidance="route")
    vec = run.make_vec(SimpleNamespace(**cfg), 1, None)
    raw = vec
    while hasattr(raw, "venv"):
        raw = raw.venv

    class Observe(gym.Wrapper):
        def reset(self, **kw):
            obs, info = super().reset(**kw)
            e = self.unwrapped
            self.metrics = FlightMetrics(e.state, e.min_altitude + 150)
            fields = (
                "task",
                "state",
                "max_time",
                "min_altitude",
                "glider",
                "wind",
                "thermals",
                "cues",
            )
            self.fingerprint = audit.fingerprint(
                SimpleNamespace(
                    **{k: getattr(e, k) for k in fields},
                    changing_sky=False,
                    sky_profile="reference",
                )
            )
            return obs, info

        def step(self, action):
            e = self.unwrapped
            wp = e.task.current_waypoint
            obs, reward, term, trunc, info = self.env.step(action)
            self.metrics.step(info, wp, e.dt)
            if term or trunc:
                self.metrics.end_turn()
                m = self.metrics
                reason = (
                    "landed_out"
                    if info["altitude"] < e.min_altitude
                    else "finished"
                    if info["task_finished"] and info["time"] <= e.max_time
                    else "timeout"
                )
                info["observed"] = dict(
                    fingerprint=self.fingerprint,
                    native_finish=int(info["task_finished"]),
                    outcome=reason,
                    seconds=info["time"],
                    limit=e.max_time,
                    min_alt=m.min_alt,
                    safe=int(reason == "finished" and m.min_alt >= e.min_altitude + 150),
                    low_s=m.low_s,
                    circle_s=m.circle_s,
                    straight_s=m.straight_s,
                )
            return obs, reward, term, trunc, info

    raw.envs[0] = Observe(raw.envs[0])
    rows = []
    try:
        for seed in seeds:
            vec.seed(seed)
            obs = vec.reset()
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, (info,) = vec.step(action)
                if done[0]:
                    rows.append(dict(panel=panel, condition=label, seed=seed, **info["observed"]))
                    break
    finally:
        vec.close()
    return rows


def main():
    import subprocess

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    engine = a.checkout.resolve()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=engine, text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain"):
        raise ValueError("use a clean checkout of the archived PR 18 revision")
    for name in ("model.zip", "config.json"):
        f = Path("models/cloud_map_agent_fs8") / name
        if (
            hashlib.sha256((engine / f).read_bytes()).digest()
            != hashlib.sha256((ROOT / f).read_bytes()).digest()
        ):
            raise ValueError("the packaged eight-frame pilot changed")
    sys.path.insert(0, str(engine))
    from soaring_rl.envs.task_generator import CORE_BUCKETS, REAL_BUCKETS

    jobs = []
    for i, label in enumerate(REAL_BUCKETS):
        for offset in range(0, 30, 6):
            start = 39000 + 1000 * i + offset
            jobs.append(
                (
                    engine,
                    (
                        "core" if label in CORE_BUCKETS else "stress",
                        label,
                        list(range(start, start + 6)),
                    ),
                )
            )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        fs = [pool.submit(replay, j) for j in jobs]
        rows = []
        for done, f in enumerate(as_completed(fs), 1):
            rows.extend(f.result())
            if done % 10 == 0:
                print(f"{done}/{len(fs)} blocks", flush=True)
    if len(rows) != 510 or len({(r["condition"], r["seed"]) for r in rows}) != 510:
        raise ValueError("incomplete previous-release benchmark")
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["seed"]))


if __name__ == "__main__":
    main()
