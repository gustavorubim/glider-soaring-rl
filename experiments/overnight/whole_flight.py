"""Optimize a standard PPO actor from complete flight outcomes on matched training scenarios."""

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
from overnight.lab import digest, save  # noqa: E402
from overnight.mission import utility  # noqa: E402


def advantages(payoffs):
    """Each flight's baseline is the average of the other stochastic flights on its task."""
    values = np.asarray(payoffs, dtype=np.float64)
    if len(values) < 2:
        raise ValueError("matched training needs at least two flights")
    return values - (values.sum() - values) / (len(values) - 1)


def matched_group(vecs, policy, seed, rng, capacity=384):
    observations = []
    buffers = [[] for _ in vecs]
    lengths = [0] * len(vecs)
    endpoints = {}
    for vec in vecs:
        vec.seed(seed)
        observations.append(vec.reset()[0])
    while len(endpoints) < len(vecs):
        active = [i for i in range(len(vecs)) if i not in endpoints]
        obs = torch.from_numpy(np.stack([observations[i] for i in active]))
        with torch.no_grad():
            dist = policy.get_distribution(obs)
            acts = dist.get_actions(deterministic=False)
            logs = dist.log_prob(acts)
            means = dist.distribution.loc
        for j, i in enumerate(active):
            buf = buffers[i]
            # Reservoir sampling is uniform over all time steps of this flight.
            slot = lengths[i] if lengths[i] < capacity else int(rng.integers(lengths[i] + 1))
            if slot < capacity:
                item = (
                    observations[i].copy(),
                    acts[j].numpy().copy(),
                    float(logs[j]),
                    means[j].numpy().copy(),
                )
                if slot == len(buf):
                    buf.append(item)
                else:
                    buf[slot] = item
            lengths[i] += 1
            applied = np.clip(acts[j].numpy(), -1, 1)
            next_obs, reward, done, (info,) = vecs[i].step(applied[None])
            if float(reward[0]) != 0:
                raise ValueError("nonzero step reward in whole-flight training")
            observations[i] = next_obs[0]
            if done[0]:
                endpoints[i] = info["audit"]
    ordered = [endpoints[i] for i in range(len(vecs))]
    if len({e["fingerprint"] for e in ordered}) != 1:
        raise ValueError("different weather or courses inside a training group")
    return ordered, buffers, lengths


def update(policy, optimizer, groups, lr_clip=0.15):
    xs = []
    ys = []
    old = []
    mus = []
    advs = []
    weights = []
    for payoff, buffer, steps in groups:
        for obs, act, logp, mean in buffer:
            xs.append(obs)
            ys.append(act)
            old.append(logp)
            mus.append(mean)
            advs.append(payoff)
            # Reweight the uniform subsample to recover the sum of action scores per flight.
            weights.append(steps / len(buffer))
    x, y, old, mu, adv, w = [
        torch.as_tensor(np.asarray(v), dtype=torch.float32)
        for v in (xs, ys, old, mus, advs, weights)
    ]
    w = w / w.mean()
    if not torch.any(adv != 0):
        return dict(samples=len(x), kl=0.0, steps=0)
    steps = 0
    for epoch in range(3):
        for ids in torch.randperm(len(x)).split(256):
            dist = policy.get_distribution(x[ids])
            ratio = (dist.log_prob(y[ids]) - old[ids]).exp()
            unclipped = ratio * adv[ids]
            clipped = ratio.clamp(1 - lr_clip, 1 + lr_clip) * adv[ids]
            loss = -(torch.minimum(unclipped, clipped) * w[ids]).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]], 0.5
            )
            optimizer.step()
            steps += 1
        with torch.no_grad():
            dist = policy.get_distribution(x).distribution
            kl = float(((dist.loc - mu).square() / (2 * dist.scale.square())).sum(-1).mean())
        if not np.isfinite(kl):
            raise ValueError("non-finite policy change")
        if kl > 0.01:
            break
    return dict(samples=len(x), kl=kl, steps=steps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--updates", type=int, default=4)
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--flights", type=int, default=3)
    a = p.parse_args()
    if a.groups < 1 or a.updates < 1 or a.flights < 2:
        raise ValueError("invalid training group size")
    cfg = json.loads(a.config.read_text())
    cfg.update(
        level="night:balanced", sky_profile="mixed", speed_guidance="route", mission_objective="off"
    )
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    actor = PPO.load(a.model, device="cpu")
    policy = actor.policy
    trainable = list(policy.mlp_extractor.policy_net.parameters()) + list(
        policy.action_net.parameters()
    )
    policy.log_std.requires_grad_(False)
    optimizer = torch.optim.Adam(trainable, lr=3e-6)
    a.out.mkdir(parents=True, exist_ok=True)
    vecs = []
    rows = []
    history = []
    total = 0
    try:
        for _ in range(a.flights):
            v = run.make_vec(SimpleNamespace(**cfg), 1, None)
            raw = v
            while hasattr(raw, "venv"):
                raw = raw.venv
            raw.envs[0] = AuditedFlight(raw.envs[0], zero_reward=True)
            vecs.append(v)
        for generation in range(a.updates):
            group_data = []
            for group in range(a.groups):
                scenario = 250000000 + 1000 * a.seed + generation * a.groups + group
                endpoints, bufs, lengths = matched_group(vecs, policy, scenario, rng)
                payoffs = [utility(v) for v in endpoints]
                advs = advantages(payoffs)
                for i, (ep, buf, steps) in enumerate(zip(endpoints, bufs, lengths, strict=True)):
                    rows.append(
                        dict(
                            update=generation + 1,
                            scenario=scenario,
                            member=i,
                            payoff=payoffs[i],
                            advantage=advs[i],
                            steps=steps,
                            **ep,
                        )
                    )
                    group_data.append((advs[i], buf, steps))
                    total += steps
                with (a.out / "training-flights.csv").open("w", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                    wr.writeheader()
                    wr.writerows(rows)
                print(
                    "update",
                    generation + 1,
                    "matched group",
                    group + 1,
                    "outcomes",
                    [v["outcome"] for v in endpoints],
                    flush=True,
                )
            stats = update(policy, optimizer, group_data)
            if generation in (0, a.updates - 1):
                actor.save(a.out / f"actor_{generation + 1}.zip")
            history.append(dict(update=generation + 1, env_steps=total, **stats))
            save(
                a.out / "training.json",
                dict(
                    parent_sha256=digest(a.model),
                    training_seed=a.seed,
                    history=history,
                    group_size=a.flights,
                    groups_per_update=a.groups,
                    updates=a.updates,
                    objective="audited terminal utility",
                ),
            )
        cfg.update(method="complete-flight actor gradient", seed=a.seed, init_model=str(a.model))
        save(a.out / "config.json", cfg)
    finally:
        for v in vecs:
            v.close()


if __name__ == "__main__":
    main()
