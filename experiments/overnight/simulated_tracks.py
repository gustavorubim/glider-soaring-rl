"""Replay an audited ranking policy and measure its track like the field recordings."""

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from track_statistics import track_metrics


class Track(gym.Wrapper):
    def reset(self, **kw):
        obs, info = super().reset(**kw)
        s = self.unwrapped.state
        self.points = [(0.0, s.x, s.y, s.alt)]
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        e = self.unwrapped
        s = e.state
        self.points.append((e.time, s.x, s.y, s.alt))
        if term or trunc:
            self.finished = np.array(self.points)
        return obs, r, term, trunc, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panel", choices=("rank", "general"), default="rank")
    p.add_argument(
        "--reference", type=Path, help="verified combined score receipt for a sealed panel"
    )
    p.add_argument(
        "--per-condition", type=int, help="use this many chronological seeds from every condition"
    )
    p.add_argument(
        "--native-step",
        type=int,
        choices=(1, 8),
        default=1,
        help="native position sampling period before the common detector",
    )
    a = p.parse_args()
    root, engine = a.root.resolve(), a.engine.resolve()
    if a.panel == "general" and (not (root / "locked.json").exists() or a.reference is None):
        p.error("shifted-flight replay needs a policy lock and verified sealed scores")
    if a.per_condition is not None and a.per_condition < 1:
        p.error("per-condition count must be positive")
    sys.path[:0] = [str(engine / "experiments"), str(engine), str(Path(__file__).resolve().parent)]
    import run
    from lab import digest, read_rows

    from overnight.audit import AuditedFlight
    from overnight.panels import cases

    torch.set_num_threads(1)
    c = json.loads((root / "state.json").read_text())["registry"][a.policy]
    path = a.reference if a.reference is not None else root / "bench/rank" / (a.policy + ".csv")
    receipt = json.loads(path.with_suffix(".json").read_text())
    if (
        digest(path) != receipt["result_sha256"]
        or receipt["identity"]["panel"] != a.panel
        or receipt["identity"]["model"] != digest(c["model"])
        or receipt["identity"]["config"] != digest(c["config"])
        or receipt["identity"]["engine"] != str(engine)
    ):
        raise ValueError("unverified ranking reference")
    expected = {(x["condition"], x["seed"]): x for x in read_rows(path)}
    cfg = json.loads(Path(c["config"]).read_text())
    model = PPO.load(c["model"], device="cpu")
    groups = {}
    for label, level, sky, seed in cases(a.panel):
        groups.setdefault((label, level, sky), []).append(seed)
    rows = []
    for (label, level, sky), seeds in groups.items():
        seeds = seeds[: a.per_condition]
        vec = run.make_vec(
            SimpleNamespace(
                **{**cfg, "level": level, "sky_profile": sky, "speed_guidance": "route"}
            ),
            1,
            None,
        )
        raw = vec
        while hasattr(raw, "venv"):
            raw = raw.venv
        trace = Track(AuditedFlight(raw.envs[0], zero_reward=True))
        raw.envs[0] = trace
        try:
            for seed in seeds:
                vec.seed(seed)
                obs = vec.reset()
                while True:
                    act, _ = model.predict(obs, deterministic=True)
                    obs, _, done, (info,) = vec.step(act)
                    if done[0]:
                        break
                result = info["audit"]
                ex = expected[label, str(seed)]
                if any(
                    str(result[k]) != ex[k]
                    for k in ("fingerprint", "outcome", "seconds", "points", "low_s")
                ):
                    raise ValueError("behavioural replay differs from scoring")
                for threshold in (2.0, 3.0, 4.0):
                    m, reason = track_metrics(trace.finished[:: a.native_step], threshold)
                    rows.append(
                        dict(
                            policy=a.policy,
                            condition=label,
                            seed=seed,
                            outcome=result["outcome"],
                            turn_deg_s=threshold,
                            status=reason,
                            **(m or {}),
                        )
                    )
        finally:
            vec.close()
        print(label, len(seeds), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        wr = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
