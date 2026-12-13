"""Evaluate whole-turn lift decisions before fitting an actor from any teacher actions."""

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
from overnight.orbit_departure import OrbitDeparture  # noqa: E402
from overnight.outcome_imitation import raw_action  # noqa: E402


def flight(env, model, seed, turns):
    env.seed(seed)
    obs = env.reset()
    rule = OrbitDeparture(turns) if turns else None
    xs = []
    ys = []
    anchors = []
    t = 0
    changed = 0
    while True:
        acts, _ = model.predict(obs, deterministic=True)
        base = acts[0]
        action = rule.action(base, obs[0].reshape(4, -1)[-1]) if rule else base
        if np.max(np.abs(action - base)) > 0.035:
            changed += 1
            if changed % 2 == 1:
                xs.append(obs[0].copy())
                ys.append(action.copy())
        if not rule and t % 40 == 0:
            anchors.append(obs[0].copy())
        obs, _, done, (info,) = env.step(action[None])
        t += 1
        if done[0]:
            break
    return (
        dict(
            condition="training:balanced",
            seed=str(seed),
            changed_s=changed,
            exits=rule.exits if rule else 0,
            completed_turns=rule.completed_turns if rule else None,
            weak_turns=rule.weak_turns if rule else None,
            **info["audit"],
        ),
        xs,
        ys,
        anchors,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tasks", type=int, default=64)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(a.config.read_text())
    if not (
        cfg["frame_stack"] == 4
        and cfg.get("wind_frame") == "course"
        and cfg.get("pilot_memory")
        and cfg.get("cloud_map")
        and cfg.get("ego_wind")
    ):
        raise ValueError(
            "the orbit decision requires four course-wind, cloud and pilot-memory frames"
        )
    cfg.update(level="night:balanced", sky_profile="mixed", speed_guidance="off")
    env = run.make_vec(SimpleNamespace(**cfg), 1, None)
    raw = env
    while hasattr(raw, "venv"):
        raw = raw.venv
    raw.envs[0] = AuditedFlight(raw.envs[0], zero_reward=True)
    model = PPO.load(a.model, device="cpu")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rows = []
    states = {1: [], 2: []}
    targets = {1: [], 2: []}
    anchors = []
    try:
        for i in range(a.tasks):
            seed = 290000000 + 1000 * a.seed + i
            baseline = None
            for option in (0, 1, 2):
                record, x, y, anchor = flight(env, model, seed, option)
                if option:
                    if record["fingerprint"] != baseline["fingerprint"]:
                        raise ValueError("unmatched training flight")
                    if record["exits"] == 0 and any(
                        record[k] != baseline[k] for k in ("outcome", "seconds", "low_s", "points")
                    ):
                        raise ValueError("unchanged rule diverged from parent")
                    states[option].extend(x)
                    targets[option].extend(y)
                else:
                    baseline = record
                    anchors.extend(anchor)
                rows.append(dict(weak_turns_required=option, **record))
            with (a.out / "flights.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            print("training scenario", i + 1, flush=True)
        groups = {k: [r for r in rows if r["weak_turns_required"] == k] for k in (0, 1, 2)}
        scores = {k: measure(v) for k, v in groups.items()}
        base = scores[0]
        deltas = {k: paired(groups[0], groups[k]) for k in (1, 2)}
        eligible = []
        for k in (1, 2):
            v = scores[k]
            h = deltas[k]
            changed = sum(r["changed_s"] > 0 for r in groups[k])
            if (
                changed >= 3
                and states[k]
                and v["finished"] >= base["finished"]
                and v["safe"] >= base["safe"]
                and v["landouts"] <= base["landouts"]
                and v["low_s"] <= base["low_s"]
                and v["cost"] <= base["cost"]
                and h["common"]
                and h["elapsed_ratio"] < 1
                and h["circle_minutes_delta"] < 0
            ):
                eligible.append(k)
        chosen = (
            max(
                eligible,
                key=lambda k: (scores[k]["finished"], scores[k]["safe"], -scores[k]["cost"]),
            )
            if eligible
            else None
        )
        save(
            a.out / "teacher.json",
            dict(
                parent_sha256=digest(a.model),
                scores=scores,
                paired=deltas,
                selected=chosen,
                intervened_flights={k: sum(x["changed_s"] > 0 for x in groups[k]) for k in (1, 2)},
            ),
        )
        if chosen is None:
            return
        # Fit only the teacher that passed as a fixed policy across the whole cohort.
        x, y, anchor = [
            torch.from_numpy(np.asarray(v, np.float32))
            for v in (states[chosen], targets[chosen], anchors)
        ]
        policy = model.policy
        params = list(policy.mlp_extractor.policy_net.parameters()) + list(
            policy.action_net.parameters()
        )
        opt = torch.optim.Adam(params, lr=2e-5)
        with torch.no_grad():
            mean = raw_action(policy, x).detach()
            goal = torch.where((y - mean.clamp(-1, 1)).abs() > 0.035, y, mean)
            anchor_mean = raw_action(policy, anchor).detach()
        for _ in range(10):
            for ids in torch.randperm(len(x)).split(128):
                ai = torch.randint(len(anchor), (len(ids),))
                loss = torch.nn.functional.smooth_l1_loss(raw_action(policy, x[ids]), goal[ids])
                loss += torch.nn.functional.mse_loss(
                    raw_action(policy, anchor[ai]), anchor_mean[ai]
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
        model.save(a.out / "student.zip")
        cfg.update(seed=a.seed, init_model=str(a.model), method="observable weak-orbit departure")
        save(a.out / "config.json", cfg)
    finally:
        env.close()


if __name__ == "__main__":
    main()
