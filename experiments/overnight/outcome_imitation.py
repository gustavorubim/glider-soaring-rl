"""Imitate successful physical training flights rescued by instrument-based exploration."""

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
from overnight.cruise_speed import CruiseSpeed  # noqa: E402
from overnight.diversion import LiftDiversion  # noqa: E402


class LocalExplorer:
    """Perturbations use measurements and internal state. Scenario seeds are never policy inputs."""

    def __init__(self, kind, rng):
        self.cruise = CruiseSpeed(kind) if kind in ("range_speed", "maccready_speed") else None
        self.diversion = (
            LiftDiversion(broad=kind == "divert_broad") if kind.startswith("divert") else None
        )
        self.kind = kind
        self.rng = rng
        self.bias = np.zeros(2)
        self.active = 0
        self.cooldown = 0
        self.sign = 1
        self.weak = 0

    def action(self, base, frame):
        if self.kind == "base":
            return base
        if self.cruise is not None:
            return self.cruise.action(base, frame)
        if self.diversion is not None:
            adjusted = self.diversion.action(base, frame)
            if self.diversion.dest is not None or self.kind != "divert_center":
                return adjusted
        action = base.copy()
        if self.kind in ("smooth", "persistent", "combined"):
            tau = 9.0 if self.kind == "smooth" else 30.0
            amplitude = np.array([0.11, 0.15]) if self.kind == "smooth" else np.array([0.21, 0.20])
            decay = math.exp(-1.0 / tau)
            self.bias = (
                decay * self.bias + math.sqrt(1.0 - decay**2) * self.rng.normal(size=2) * amplitude
            )
            action += self.bias
        if self.kind in ("center", "combined", "divert_center"):
            short, long, gross, _, _, fwd, right, mass = frame[-8:]
            short *= 3
            long *= 3
            gross *= 3
            height = frame[4] * 1000
            self.cooldown = max(0, self.cooldown - 1)
            if (
                not self.active
                and not self.cooldown
                and 55 < height < 950
                and short > 0.9
                and gross > 0.15
            ):
                self.active = 1
                self.sign = 1 if (right if abs(right) > 0.12 else action[0]) >= 0 else -1
            if self.active:
                self.weak = self.weak + 1 if gross < -0.1 or short < 0.35 else 0
                if self.weak >= 10 or self.active >= 150 or height > 1100:
                    self.active = 0
                    self.cooldown = 55
                    self.weak = 0
                else:
                    self.active += 1
                    x, y = 180 * np.arctanh(np.clip([fwd, right], -0.99, 0.99))
                    radius = 80.0
                    dist = math.hypot(x, y)
                    bank = self.sign * math.atan(22.5**2 / (9.81 * radius))
                    if mass > 0.18 and dist > 12:
                        # Tangent to the desired circle plus a bounded radial correction.
                        radial = max(-0.8, min(2.0, (dist - radius) / radius))
                        err = math.atan2(radial * y - self.sign * x, radial * x + self.sign * y)
                        bank += 0.48 * err
                    action[0] = 0.2 * action[0] + 0.8 * np.clip(
                        bank / math.radians(60), -0.72, 0.72
                    )
                    action[1] = 0.2 * action[1] + 0.8 * (-0.15)
        return np.clip(action, -1, 1).astype(np.float32)


def project(obs, width):
    return obs.reshape(len(obs), 4, -1)[:, :, : width // 4].reshape(len(obs), width)


def flight(vec, model, seed, kind, rng):
    vec.seed(seed)
    obs = vec.reset()
    explorer = LocalExplorer(kind, rng)
    xs = []
    ys = []
    steps = 0
    while True:
        base, _ = model.predict(project(obs, model.observation_space.shape[0]), deterministic=True)
        action = explorer.action(base[0], obs[0].reshape(4, -1)[-1])
        if steps % 5 == 0 and (explorer.cruise is None or abs(action[1] - base[0, 1]) > 0.035):
            xs.append(obs[0].copy())
            ys.append(action.copy())
        obs, _, done, (info,) = vec.step(action[None])
        steps += 1
        if done[0]:
            break
    idx = rng.choice(len(xs), min(640, len(xs)), replace=False)
    return info["audit"], np.asarray(xs)[idx], np.asarray(ys)[idx]


def raw_action(policy, x):
    feats = policy.extract_features(x, policy.pi_features_extractor)
    return policy.action_net(policy.mlp_extractor.forward_actor(feats))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument(
        "--expert-model",
        type=Path,
        action="append",
        default=[],
        help="registered learned alternatives evaluated on matched training seeds",
    )
    p.add_argument(
        "--mirror-examples",
        action="store_true",
        help="reflect successful flight observations and bank labels",
    )
    p.add_argument("--save-examples", action="store_true")
    p.add_argument(
        "--require-reserve",
        action="store_true",
        help="imitate only complete flights that always stayed above the reserve",
    )
    p.add_argument(
        "--cruise-exploration",
        action="store_true",
        help="compare pitch-only still-air range and measured-climb speed-to-fly teachers",
    )
    p.add_argument(
        "--search-exploration",
        action="store_true",
        help="compare instrument-only search diversion teachers",
    )
    p.add_argument("--training-level", default="night:departure")
    a = p.parse_args()
    if a.cruise_exploration and (a.search_exploration or a.expert_model):
        p.error("choose one exploration teacher family")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    cfg = json.loads(a.config.read_text())
    if a.cruise_exploration and not (
        cfg.get("ego_wind")
        and cfg.get("wind_frame") == "course"
        and cfg.get("obs") == "ego"
        and cfg.get("frame_stack") == 4
    ):
        p.error("pitch-only teachers require a four-frame egocentric policy with course wind")
    cfg.update(
        level=a.training_level,
        eval_level="night:ordinary",
        sky_profile="mixed",
        pilot_memory=True,
        speed_guidance="off",
        seed=a.seed,
        init_model=str(a.model),
    )
    vec = run.make_vec(SimpleNamespace(**cfg), 1, None)
    raw = vec
    while hasattr(raw, "venv"):
        raw = raw.venv
    raw.envs[0] = AuditedFlight(raw.envs[0])
    parent = PPO.load(a.model, device="cpu")
    alternatives = [
        (f"expert_{i}", PPO.load(path, device="cpu"), "base")
        for i, path in enumerate(a.expert_model)
    ]
    if not alternatives:
        alternatives = [
            (kind, parent, kind) for kind in ("smooth", "persistent", "center", "combined")
        ]
    if a.search_exploration:
        alternatives = [(k, parent, k) for k in ("divert", "divert_broad", "divert_center")]
    if a.cruise_exploration:
        alternatives = [(k, parent, k) for k in ("range_speed", "maccready_speed")]
    elite_x = []
    elite_y = []
    anchors = []
    rows = []
    seed_base = 120000000 + 1000 * a.seed
    try:
        for i in range(a.episodes):
            seed = seed_base + i
            b, x, _ = flight(vec, parent, seed, "base", np.random.default_rng([seed, 0]))
            anchors.append(x)
            rows.append(dict(seed=seed, kind="base", picked=0, **b))
            chosen = None
            value = None
            for v, (kind, expert, exploration) in enumerate(alternatives, 1):
                res, x, y = flight(vec, expert, seed, exploration, np.random.default_rng([seed, v]))
                if res["fingerprint"] != b["fingerprint"]:
                    raise ValueError("unmatched training task")
                rows.append(dict(seed=seed, kind=kind, picked=0, **res))
                if not len(x) or res["outcome"] != "finished" or res["low_s"] > b["low_s"]:
                    continue
                if a.require_reserve and not res["safe"]:
                    continue
                if b["outcome"] == "finished" and (
                    res["seconds"] > b["seconds"] * 0.98 or res["safe"] < b["safe"]
                ):
                    continue
                key = (res["safe"], -res["seconds"], -res["circle_s"])
                if value is None or key > value:
                    chosen = (len(rows) - 1, x, y)
                    value = key
            if chosen:
                j, x, y = chosen
                rows[j]["picked"] = 1
                elite_x.append(x)
                elite_y.append(y)
            with (a.out / "demonstrations.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            print("training task", i + 1, "eligible demonstrations", len(elite_x), flush=True)
        (a.out / "demonstration_stats.json").write_text(
            json.dumps(dict(tasks=a.episodes, eligible=len(elite_x), seed_base=seed_base)) + "\n"
        )
        if len(elite_x) < 3:
            print("Too few improved complete flights; no imitation checkpoint.")
            return
        model = PPO(
            "MlpPolicy",
            vec,
            device="cpu",
            seed=a.seed,
            n_steps=2048,
            batch_size=256,
            learning_rate=1e-5,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            verbose=0,
        )
        model.policy.load_state_dict(
            run.widen_obs(parent.policy.state_dict(), model.policy.state_dict(), 4)
        )
        pol = model.policy
        trainable = list(pol.mlp_extractor.policy_net.parameters()) + list(
            pol.action_net.parameters()
        )
        opt = torch.optim.Adam(trainable, lr=2e-5)
        X = torch.from_numpy(np.concatenate(elite_x))
        Y = torch.from_numpy(np.concatenate(elite_y))
        A = torch.from_numpy(np.concatenate(anchors))
        if a.save_examples:
            np.savez_compressed(
                a.out / "training_examples.npz", X=X.numpy(), Y=Y.numpy(), anchors=A.numpy()
            )
        if a.mirror_examples:
            from soaring_rl.envs.reflection import permutation

            ix, sgn = permutation(X.shape[1] // 4, 4)
            X = torch.cat((X, X[:, ix] * torch.from_numpy(sgn)), dim=0)
            Y = torch.cat((Y, Y * torch.tensor([-1.0, 1.0])), dim=0)
        with torch.no_grad():
            raw_src = raw_action(pol, X).detach()
            # On dimensions without teacher intervention, preserve the original unconstrained mean.
            targets = torch.where((Y - raw_src.clamp(-1, 1)).abs() > 0.035, Y, raw_src)
            anchor_targets = raw_action(pol, A).detach()
        for epoch in range(1, a.epochs + 1):
            for ids in torch.randperm(len(X)).split(256):
                ai = torch.randint(len(A), (len(ids),))
                loss = torch.nn.functional.smooth_l1_loss(raw_action(pol, X[ids]), targets[ids])
                loss += torch.nn.functional.mse_loss(raw_action(pol, A[ai]), anchor_targets[ai])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 0.5)
                opt.step()
            if epoch in (4, a.epochs):
                model.save(a.out / f"actor_{epoch}.zip")
        cfg.update(
            name="outcome_imitation",
            episodes=a.episodes,
            epochs=a.epochs,
            method="matched successful training-flight imitation",
            expert_sha256=[
                hashlib.sha256(path.read_bytes()).hexdigest() for path in a.expert_model
            ],
            mirror_examples=a.mirror_examples,
            require_reserve=a.require_reserve,
        )
        (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    finally:
        vec.close()


if __name__ == "__main__":
    main()
