"""Paired development flights for the generalist pilot review. Run from the repo root."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import run  # noqa: E402
from overnight.audit import AuditedFlight  # noqa: E402
from profiles import profile  # noqa: E402

from soaring_rl.envs.speed_guidance import SpeedGuidance  # noqa: E402

CASES = [
    ("test:boss", "reference"),
    ("night:many", "shifted"),
    ("night:sparse", "shifted"),
    ("night:wind", "shifted"),
]


def segments(track):
    """Reconstruct FlightMetrics runs. Each row is one second, including the last step."""
    direction = start = 0
    angle = 0
    for i, (turn, bank, _, _) in enumerate(track + [(0, 0, 0, 0)]):
        sign = (1 if turn > 0 else -1) if abs(bank) >= 15 and abs(turn) > 1e-8 else 0
        if direction != sign:
            if angle >= math.radians(270):
                yield track[start:i]
            start, angle, direction = i, 0, sign
        if sign:
            angle += abs(turn)


def motion(track):
    bank = [0.0] + [x[1] for x in track]
    changes = [b - a for a, b in zip(bank, bank[1:])]
    flips = [
        i
        for i, (a, b) in enumerate(zip(changes, changes[1:]), 1)
        if a * b < 0 and min(abs(a), abs(b)) >= 10
    ]
    autonomous = [i for i, x in enumerate(track) if x[3] is False]
    assert autonomous
    return dict(
        policy_s=len(autonomous),
        roll_limits=sum(abs(changes[i]) >= 29.99 for i in autonomous),
        rapid_reversals=sum(track[i][3] is False and track[i - 1][3] is False for i in flips),
        mean_abs_roll=sum(abs(changes[i]) for i in autonomous) / len(autonomous),
        first_rapid_example=next(
            (
                str([round(float(b), 1) for b in bank[i - 1 : i + 2]])
                for i in flips
                if track[i][3] is False and track[i - 1][3] is False
            ),
            "",
        ),
    )


def fly(model, vec, controller, seed, detail):
    vec.seed(seed)
    obs = vec.reset()
    track = []
    state = controller.unwrapped.state
    start = state.alt
    heading = state.heading
    while True:
        act, _ = model.predict(obs, deterministic=True)
        obs, _, done, (info,) = vec.step(act)
        end = info["altitude"]
        h = math.radians(info["heading"])
        # VecEnv resets the guidance flags on the terminal step, so omit that flag.
        active = None if done[0] else controller.final_active
        track.append(
            (math.remainder(h - heading, 2 * math.pi), info["bank_angle"], end - start, active)
        )
        heading, start = h, end
        if done[0]:
            break
    audit = info["audit"]
    turns = list(segments(track))
    assert sum(map(len, turns)) == audit["circle_s"]
    losing = [t for t in turns if sum(x[2] for x in t) <= 0]
    return dict(
        **audit,
        **(motion(track) if detail else {}),
        runs=len(turns),
        non_gaining_runs=len(losing),
        non_gaining_s=sum(map(len, losing)),
        steep_s=sum(abs(x[1]) >= 45 for x in track),
        guided_s=sum(x[3] is True for x in track),
        guided_entries=sum(
            x[3] is True and (i == 0 or not track[i - 1][3]) for i, x in enumerate(track)
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--motion", action="store_true", help="Replay first seed per family for bank changes"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/results/generalist-review")
    options = parser.parse_args()
    detail = options.motion
    torch.set_num_threads(1)
    out = options.out
    out.mkdir(parents=True, exist_ok=True)
    checks = {}
    with (out / ("motion.csv" if detail else "flights.csv")).open("x", newline="") as f:
        writer = None
        for name in ["completion", "cruise"]:
            weights, config, guidance = profile(name)
            model = PPO.load(weights, device="cpu")
            for j, (level, sky) in enumerate(CASES):
                args = SimpleNamespace(
                    **{
                        **json.loads(config.read_text()),
                        "level": level,
                        "sky_profile": sky,
                        "speed_guidance": guidance,
                    }
                )
                vec = run.make_vec(args, 1, None)
                try:
                    raw = vec
                    while hasattr(raw, "venv"):
                        raw = raw.venv
                    ctrl = raw.envs[0]
                    while not isinstance(ctrl, SpeedGuidance):
                        ctrl = ctrl.env
                    raw.envs[0] = AuditedFlight(raw.envs[0], zero_reward=True)
                    for i in range(1 if detail else 3):
                        seed = 82131000 + 1000 * j + i
                        row = fly(model, vec, ctrl, seed, detail)
                        assert checks.setdefault(seed, row["fingerprint"]) == row["fingerprint"]
                        row.update(agent=name, level=level, sky=sky, seed=seed)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        f.flush()
                        print(name, level, seed, row["outcome"], flush=True)
                finally:
                    vec.close()


if __name__ == "__main__":
    main()
