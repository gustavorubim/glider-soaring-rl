"""Use complementary trained pilots to teach high-speed cruise and lower-altitude recovery."""

import argparse
import csv
import json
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
from overnight.lab import digest, measure, paired, save  # noqa: E402
from overnight.outcome_imitation import raw_action  # noqa: E402


def cruise_fraction(clearance_m):
    """Blend continuously across an indicated 450–850 m above the landout floor."""
    u = float(np.clip((clearance_m - 450) / 400, 0, 1))
    return u * u * (3 - 2 * u)


def flight(vec, fast, safe, seed, role, rng):
    vec.seed(seed)
    obs = vec.reset()
    xs, ys = [], []
    step = 0
    while True:
        if role == "fast":
            command, _ = fast.predict(obs, deterministic=True)
        elif role == "safe":
            command, _ = safe.predict(obs, deterministic=True)
        else:
            w = cruise_fraction(1000 * obs[0].reshape(4, -1)[-1, 4])
            fa, _ = fast.predict(obs, deterministic=True)
            sa, _ = safe.predict(obs, deterministic=True)
            command = w * fa + (1 - w) * sa
            if step % 5 == 0:
                xs.append(obs[0].copy())
                ys.append(command[0].copy())
        obs, _, done, (info,) = vec.step(command)
        step += 1
        if done[0]:
            break
    if xs:
        idx = rng.choice(len(xs), min(450, len(xs)), replace=False)
        return info["audit"], np.asarray(xs)[idx], np.asarray(ys)[idx]
    return info["audit"], None, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fast", type=Path, required=True)
    p.add_argument("--safe", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--safe-config", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", type=int, default=72)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    fast, safe = [PPO.load(path, device="cpu") for path in (a.fast, a.safe)]
    cfg = json.loads(a.config.read_text())
    recovery_cfg = json.loads(a.safe_config.read_text())
    inputs = ("obs", "frame_stack", "ego_wind", "wind_frame", "cloud_map", "pilot_memory")
    if (
        fast.observation_space.shape != safe.observation_space.shape
        or any(cfg.get(k) != recovery_cfg.get(k) for k in inputs)
        or not cfg["pilot_memory"]
        or cfg["frame_stack"] != 4
    ):
        raise ValueError("both teachers must have the same memory instruments")
    cfg.update(level="night:balanced", sky_profile="mixed", speed_guidance="off")
    env = run.make_vec(SimpleNamespace(**cfg), 1, None)
    raw = env
    while hasattr(raw, "venv"):
        raw = raw.venv
    raw.envs[0] = AuditedFlight(raw.envs[0], zero_reward=True)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    xs = []
    ys = []
    try:
        for i in range(a.tasks):
            seed = 204000000 + 1000 * a.seed + i
            results = {}
            for role in ("fast", "safe", "blend"):
                res, x, y = flight(env, fast, safe, seed, role, np.random.default_rng([a.seed, i]))
                row = dict(condition="night:balanced@mixed", seed=seed, role=role, **res)
                results[role] = row
                rows.append(row)
                if role == "blend":
                    if any(r["fingerprint"] != row["fingerprint"] for r in results.values()):
                        raise ValueError("different training scenarios")
                    # Use every trajectory, including landouts. This stage distils a
                    # fixed teacher and evaluates that teacher separately from the student.
                    xs.append(x)
                    ys.append(y)
            with (a.out / "training-flights.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            print("training scenario", i + 1, flush=True)
        groups = {n: [r for r in rows if r["role"] == n] for n in ("fast", "safe", "blend")}
        scores = {n: measure(group) for n, group in groups.items()}
        b = scores["blend"]
        f = scores["fast"]
        paired_scores = {n: paired(groups[n], groups["blend"]) for n in ("fast", "safe")}
        # This budget gate uses only new training courses. It closes if faster
        # cruise trades away more than one finish or increases low-altitude time.
        admit = (
            b["finished"] >= f["finished"] - 1
            and b["landouts"] <= f["landouts"] + 1
            and b["low_s"] <= f["low_s"]
            and b["safe"] >= f["safe"]
            and b["cost"] <= f["cost"] + 0.01
        )
        save(
            a.out / "teacher.json",
            dict(
                scores=scores,
                paired=paired_scores,
                fit_student=admit,
                fast_sha256=digest(a.fast),
                safe_sha256=digest(a.safe),
                seed=a.seed,
                tasks=a.tasks,
            ),
        )
        if not admit:
            return
        x, y = [torch.from_numpy(np.concatenate(data).astype(np.float32)) for data in (xs, ys)]
        # Preserve unbounded means when the teacher's clipped action is identical.
        pol = fast.policy
        params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
        opt = torch.optim.Adam(params, lr=1.5e-5)
        with torch.no_grad():
            src = raw_action(pol, x).detach()
            targets = torch.where((y - src.clamp(-1, 1)).abs() > 0.025, y, src)
        for epoch in range(8):
            for idx in torch.randperm(len(x)).split(256):
                loss = torch.nn.functional.smooth_l1_loss(raw_action(pol, x[idx]), targets[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
        fast.save(a.out / "student.zip")
        cfg.update(
            method="clearance-conditioned policy distillation", init_model=str(a.fast), seed=a.seed
        )
        save(a.out / "config.json", cfg)
    finally:
        env.close()


if __name__ == "__main__":
    main()
