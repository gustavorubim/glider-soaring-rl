"""Separate software-dependent policy inference from simulator response on previously scored flights."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO


class AppliedControl(gym.Wrapper):
    def step(self, action):
        self.last = np.asarray(action).copy()
        result = self.env.step(action)
        e = self.unwrapped
        s = e.state
        self.after = np.array(
            (
                e.time,
                s.x,
                s.y,
                s.alt,
                s.airspeed,
                s.bank,
                s.heading,
                s.wind_x,
                s.wind_y,
                e.sensed_lift,
                e.pilot_altitude,
            )
        )
        return result


def replay(run, audit, model, cfg, level, sky, seed, applied=None, reference=None):
    mode = "off" if applied is not None else "route"
    v = run.make_vec(
        SimpleNamespace(**{**cfg, "level": level, "sky_profile": sky, "speed_guidance": mode}),
        1,
        None,
    )
    raw = v
    while hasattr(raw, "venv"):
        raw = raw.venv
    inner = raw.envs[0]
    while hasattr(inner.env, "env"):
        inner = inner.env
    tap = AppliedControl(inner.env)
    inner.env = tap
    raw.envs[0] = audit(raw.envs[0], zero_reward=True)
    observations = []
    requested = []
    actions = []
    states = []
    inference_errors = []
    terminal = None
    try:
        v.seed(seed)
        obs = v.reset()
        i = 0
        while applied is None or i < len(applied):
            if applied is None:
                action, _ = model.predict(obs, deterministic=True)
            else:
                action = applied[i : i + 1]
                if reference is not None:
                    new, _ = model.predict(reference["obs"][i : i + 1], deterministic=True)
                    inference_errors.append(np.max(np.abs(new[0] - reference["requested"][i])))
            observations.append(obs[0].copy())
            requested.append(action[0].copy())
            obs, _, done, (info,) = v.step(action)
            actions.append(tap.last.copy())
            states.append(tap.after.copy())
            i += 1
            if done[0]:
                terminal = {
                    k: info["audit"][k]
                    for k in ("fingerprint", "outcome", "seconds", "points", "low_s", "min_alt")
                }
                break
    finally:
        v.close()
    return dict(
        obs=np.asarray(observations),
        requested=np.asarray(requested),
        applied=np.asarray(actions),
        state=np.asarray(states),
        inference_errors=np.asarray(inference_errors),
    ), terminal


def comparison(ref, observed):
    n = min(len(ref["state"]), len(observed["state"]))
    delta = observed["state"][:n] - ref["state"][:n]
    pos = np.linalg.norm(delta[:, 1:4], axis=1)

    def first(mask):
        idx = np.flatnonzero(mask)
        return int(idx[0] + 1) if len(idx) else None

    return dict(
        prefix_steps=n,
        original_steps=len(ref["state"]),
        comparison_steps=len(observed["state"]),
        first_position_difference_over_micrometre=first(pos > 1e-6),
        first_position_difference_over_metre=first(pos > 1.0),
        max_position_difference_m=float(pos.max()),
        max_altitude_difference_m=float(np.abs(delta[:, 3]).max()),
        first_applied_control_difference=first(
            np.any(ref["applied"][:n] != observed["applied"][:n], axis=1)
        ),
        max_applied_control_delta=float(np.abs(ref["applied"][:n] - observed["applied"][:n]).max()),
        initial_cockpit_bitwise_equal=bool(np.array_equal(ref["obs"][0], observed["obs"][0])),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--policy", required=True)
    p.add_argument("--condition", required=True)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--reference", type=Path)
    a = p.parse_args()
    root = a.root.resolve()
    eng = a.engine.resolve()
    sys.path[:0] = [str(eng / "experiments"), str(eng)]
    import run

    from overnight.audit import AuditedFlight

    c = json.loads((root / "state.json").read_text())["registry"][a.policy]
    cfg = json.loads(Path(c["config"]).read_text())
    model = PPO.load(c["model"], device="cpu")
    torch.set_num_threads(1)
    level, sky = a.condition.split("@")
    own, end = replay(run, AuditedFlight, model, cfg, level, sky, a.seed)
    a.out.mkdir(exist_ok=True, parents=True)
    summary = dict(policy=a.policy, condition=a.condition, seed=a.seed, closed_loop=end)
    if a.reference is None:
        np.savez_compressed(a.out / "tape.npz", **own)
    else:
        with np.load(a.reference, allow_pickle=False) as f:
            ref = {k: f[k] for k in ("obs", "state", "applied", "requested")}
        forced, end_forced = replay(
            run,
            AuditedFlight,
            model,
            cfg,
            level,
            sky,
            a.seed,
            applied=ref["applied"],
            reference=ref,
        )
        e = forced["inference_errors"]
        summary.update(
            closed_difference=comparison(ref, own),
            forced_endpoint=end_forced,
            forced_difference=comparison(ref, forced),
            fresh_inference_on_original_observations=dict(
                n=len(e),
                different=int((e > 0).sum()),
                max_abs=float(e.max()),
                first_different=int(np.flatnonzero(e > 0)[0] + 1) if np.any(e > 0) else None,
            ),
        )
    (a.out / "trace.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
