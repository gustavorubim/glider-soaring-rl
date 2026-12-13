"""Test a single thermal departure or extension from an identical training-flight prefix."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from stable_baselines3 import PPO

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
import run  # noqa: E402

from overnight.audit import AuditedFlight  # noqa: E402
from overnight.lab import digest, save  # noqa: E402
from overnight.outcome_imitation import raw_action  # noqa: E402
from soaring_rl.envs.glider_dynamics import GliderDynamics  # noqa: E402


class ClimbDecision:
    """First sustained turn at sufficient height. Every input is a cockpit observation."""

    def __init__(self):
        self.angle = 0.0
        self.direction = 0

    def point(self, frame):
        yaw = float(frame[9]) * 0.3
        direction = int(np.sign(yaw)) if abs(frame[8]) >= 0.25 else 0
        if direction != self.direction or not direction:
            self.angle = 0.0
        self.direction = direction
        self.angle += abs(yaw) if direction else 0.0
        return (
            self.angle >= math.radians(210)
            and frame[11] > 0.5
            and 500 < 1000 * frame[4]
            and 3 * frame[-7] > 0.45
        )

    def command(self, kind, frame, base):
        if kind == "depart":
            # Cancel the measured crosswind in the waypoint's coordinate frame.
            rel = math.atan2(frame[0], frame[1])
            cross = 10 * float(frame[13])
            desired = rel - math.asin(float(np.clip(cross / 29, -0.95, 0.95)))
            error = math.remainder(desired, 2 * math.pi)
            bank = float(np.clip(1.3 * error, -0.65, 0.65))
            return np.array([bank, (29.0 - GliderDynamics.V_BEST_LD) / 10], dtype=np.float32)
        # Bounded continuation in the original turn direction. The parent can
        # adjust its bank magnitude while continuing to sample the same lift.
        bank = self.direction * np.clip(abs(base[0]), 0.48, 0.70)
        return np.array([bank, -0.15], dtype=np.float32)


def frame(obs):
    return obs[0].reshape(4, -1)[-1]


def parent_flight(vec, model, seed):
    vec.seed(seed)
    obs = vec.reset()
    trigger = ClimbDecision()
    prefix, anchors = [], []
    stamp = hashlib.sha256()
    fork, fork_sign = None, None
    step = 0
    while True:
        if fork is None:
            stamp.update(obs.tobytes())
            if trigger.point(frame(obs)):
                fork, fork_sign = step, trigger.direction
        if step % 40 == 0:
            anchors.append(obs[0].copy())
        action, _ = model.predict(obs, deterministic=True)
        if fork is None:
            prefix.append(action.copy())
        obs, _, done, (info,) = vec.step(action)
        step += 1
        if done[0]:
            return info["audit"], fork, fork_sign, prefix, stamp.digest(), anchors


def intervention(vec, model, seed, prefix, expected, sign, kind):
    vec.seed(seed)
    obs = vec.reset()
    stamp = hashlib.sha256()
    for action in prefix:
        stamp.update(obs.tobytes())
        obs, _, done, _ = vec.step(action)
        if done[0]:
            raise ValueError("matched prefix ended early")
    stamp.update(obs.tobytes())
    if stamp.digest() != expected:
        raise ValueError("matched prefix observations differ")
    choice = ClimbDecision()
    choice.direction = sign
    xs, ys = [], []
    active = True
    step = 0
    while True:
        base, _ = model.predict(obs, deterministic=True)
        f = frame(obs)
        # Both perturbations are bounded in duration and release near the reserve.
        active = active and step < 50 and float(f[4]) > 0.35
        if kind == "stay" and step >= 12 and 3 * float(f[-6]) < -0.7:
            active = False
        if active:
            action = choice.command(kind, f, base[0])[None]
            if step % 2 == 0:
                xs.append(obs[0].copy())
                ys.append(action[0].copy())
        else:
            action = base
        obs, _, done, (info,) = vec.step(action)
        step += 1
        if done[0]:
            return info["audit"], xs, ys


def qualifies(base, result):
    return (
        result["outcome"] == "finished"
        and result["safe"] >= base["safe"]
        and result["low_s"] <= base["low_s"]
        and (base["outcome"] != "finished" or result["seconds"] <= 0.98 * base["seconds"])
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tasks", type=int, default=120)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(a.config.read_text())
    if not (cfg["pilot_memory"] and cfg["wind_frame"] == "course" and cfg["frame_stack"] == 4):
        raise ValueError("expected course wind and four frames of instrument memory")
    cfg.update(level="night:balanced", sky_profile="mixed", speed_guidance="off")
    vec = run.make_vec(SimpleNamespace(**cfg), 1, None)
    raw = vec
    while hasattr(raw, "venv"):
        raw = raw.venv
    raw.envs[0] = AuditedFlight(raw.envs[0], zero_reward=True)
    torch.set_num_threads(1)
    model = PPO.load(a.model, device="cpu")
    torch.manual_seed(a.seed)
    X, Y, anchors, winners = [], [], [], []
    rows = []
    try:
        for i in range(a.tasks):
            seed = 180000000 + a.seed * 1000 + i
            base, fork, sign, prefix, stamp, anchor = parent_flight(vec, model, seed)
            anchors.extend(anchor)
            record = dict(seed=seed, fork_step=fork, prefix_sha256=stamp.hex())
            rows.append(dict(**record, kind="parent", selected=0, **base))
            options = []
            if fork is not None:
                for kind in ("depart", "stay"):
                    result, x, y = intervention(vec, model, seed, prefix, stamp, sign, kind)
                    if base["fingerprint"] != result["fingerprint"]:
                        raise ValueError("unmatched scenario")
                    rows.append(dict(**record, kind=kind, selected=0, **result))
                    if x and qualifies(base, result):
                        options.append(
                            (
                                (result["safe"], -result["seconds"], -result["circle_s"]),
                                len(rows) - 1,
                                x,
                                y,
                                kind,
                            )
                        )
            if options:
                _, row, x, y, kind = max(options, key=lambda v: v[0])
                rows[row]["selected"] = 1
                X.extend(x)
                Y.extend(y)
                winners.append(kind)
            with (out / "decisions.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            print("task", i + 1, "eligible decisions", len(winners), flush=True)
        save(
            out / "decisions.json",
            dict(
                parent_sha256=digest(a.model),
                tasks=a.tasks,
                tested=sum(r["kind"] == "depart" for r in rows),
                picked={k: winners.count(k) for k in ("depart", "stay")},
            ),
        )
        if len(winners) < 5:
            return
        x, y, anchor = [
            torch.from_numpy(np.asarray(data, dtype=np.float32)) for data in (X, Y, anchors)
        ]
        pol = model.policy
        params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
        opt = torch.optim.Adam(params, lr=2e-5)
        with torch.no_grad():
            target = raw_action(pol, x).detach()
            target = torch.where((y - target.clamp(-1, 1)).abs() > 0.035, y, target)
            baseline = raw_action(pol, anchor).detach()
        for epoch in range(1, 13):
            for ids in torch.randperm(len(x)).split(128):
                ids_anchor = torch.randint(len(anchor), (len(ids),))
                loss = torch.nn.functional.smooth_l1_loss(raw_action(pol, x[ids]), target[ids])
                loss += torch.nn.functional.mse_loss(
                    raw_action(pol, anchor[ids_anchor]), baseline[ids_anchor]
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
        model.save(out / "actor.zip")
        cfg.update(
            method="matched thermal decision imitation", seed=a.seed, init_model=str(a.model)
        )
        save(out / "config.json", cfg)
    finally:
        vec.close()


if __name__ == "__main__":
    main()
