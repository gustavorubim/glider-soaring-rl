"""Replay a frozen policy with the task score independent of shaped returns."""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from stable_baselines3 import PPO

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
import run  # noqa: E402

from overnight.audit import AuditedFlight  # noqa: E402
from overnight.panels import cases  # noqa: E402


def replay(model, cfg, group, mode, neutral, *, energy_exchange=False, command_acceleration=None):
    label, level, profile, seeds = group
    args = SimpleNamespace(
        **{**cfg, "level": level, "sky_profile": profile, "speed_guidance": mode}
    )
    if command_acceleration is not None:
        vec = run.make_vec(
            args,
            1,
            None,
            energy_exchange=energy_exchange,
            command_acceleration=command_acceleration,
        )
    elif energy_exchange:
        vec = run.make_vec(args, 1, None, energy_exchange=True)
    else:
        vec = run.make_vec(args, 1, None)
    raw = vec
    while hasattr(raw, "venv"):
        raw = raw.venv
    raw.envs[0] = AuditedFlight(raw.envs[0], zero_reward=neutral)
    rows = []
    try:
        for seed in seeds:
            vec.seed(seed)
            obs = vec.reset()
            while True:
                act, _ = model.predict(obs, deterministic=True)
                obs, _, done, (info,) = vec.step(act)
                if done[0]:
                    break
            rows.append(dict(condition=label, seed=seed, **info["audit"]))
    finally:
        vec.close()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--panel",
        choices=[
            "screen",
            "rank",
            "confirm",
            "general",
            "core",
            "stress",
            "streets",
            "null",
            "polar",
            "soundings",
            "sonde_dev",
        ],
        required=True,
    )
    p.add_argument("--mode", choices=["off", "route"], default="route")
    p.add_argument("--condition")
    p.add_argument("--count", type=int)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument(
        "--seed-shift", type=int, default=0, help="alternate discovery block, screen only"
    )
    p.add_argument("--neutral", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(a.config.read_text())
    model = PPO.load(a.model, device="cpu")
    if a.seed_shift and a.panel != "screen":
        raise ValueError("Only screening seeds may be shifted")
    groups = {}
    for label, level, profile, seed in cases(a.panel):
        if not a.condition or label == a.condition:
            groups.setdefault((label, level, profile), []).append(seed + a.seed_shift)
    if not groups:
        raise ValueError("unknown condition")
    rows = []
    for (label, level, profile), seeds in groups.items():
        subset = seeds[a.offset :] if a.count is None else seeds[a.offset : a.offset + a.count]
        rows.extend(replay(model, cfg, (label, level, profile, subset), a.mode, a.neutral))
    if not rows:
        raise ValueError("empty panel slice")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, a.out)
    print(
        json.dumps(
            dict(
                episodes=len(rows),
                finished=sum(r["outcome"] == "finished" for r in rows),
                model=hashlib.sha256(a.model.read_bytes()).hexdigest(),
                panel=a.panel,
            )
        )
    )


if __name__ == "__main__":
    main()
