"""Offline preferences from copied flights, then ordinary autonomous PPO."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from autonomous import PPO, frozen, make_vec
from fork_flights import OPTIONS, OUT, PACKAGE, PARENT, REPORT, digest, study
from full_pilot_train import Monitor

SEEDS = (165110000, 165120000, 165130000)
RECIPES = ("practice", "short", "long", "value")
STEPS = 24 * 8192


def dataset(stage):
    df = pd.read_csv(REPORT / f"{stage}.csv")
    idx = ["seed", "tick"]
    ordered = df.set_index(idx + ["option"]).sort_index()
    values = [ordered[f"value_{h}"].unstack()[list(OPTIONS)] for h in (120, 480)]
    assert all(np.isfinite(v).all().all() for v in values)
    parts = []
    for seed, group in values[0].groupby(level="seed"):
        with np.load(OUT / stage / f"{seed}.npz") as z:
            assert len(group) == len(z["valid"]) and z["valid"][:, :, 0].all()
            parts.append(tuple(z[k] for k in ("obs", "act", "valid", "anchor")))
    return (
        values[0].index,
        *(v.to_numpy() for v in values),
        *(np.concatenate(p) for p in zip(*parts, strict=True)),
    )


def choose(scores):
    gain = scores - scores[:, :1]
    return np.where(gain.max(axis=1) > 0.4, gain.argmax(axis=1), 0)


def folds(groups, seed):
    ids, inverse = np.unique(groups, return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(ids)) % 5)[inverse]


def features(obs):
    frames = obs.reshape(-1, 8, 88)
    # Only the original cockpit channels at and before the fork.
    return np.column_stack([frames[:, -1, :14], frames[:, 0, :14], frames[:, :, 14:63].mean(1)])


def fit_value(obs, scores, seed):
    x = torch.as_tensor(features(obs), dtype=torch.float32)
    mean = x.mean(0)
    std = x.std(0, unbiased=False).clamp(min=0.1)
    y = torch.tensor((scores[:, 1:] - scores[:, :1]).clip(-8, 8), dtype=torch.float32)
    models = []
    for i in range(5):
        torch.manual_seed(seed + i)
        net = torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], 48), torch.nn.Tanh(), torch.nn.Linear(48, 4)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.03)
        for _ in range(45):
            loss = torch.nn.functional.smooth_l1_loss(net((x - mean) / std), y, beta=2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        models.append(net.state_dict())
    return dict(mean=mean, std=std, models=models)


@torch.no_grad()
def predict_value(weights, obs):
    x = (torch.tensor(features(obs)) - weights["mean"]) / weights["std"]
    preds = []
    for state in weights["models"]:
        hidden = torch.tanh(torch.nn.functional.linear(x, state["0.weight"], state["0.bias"]))
        preds.append(torch.nn.functional.linear(hidden, state["2.weight"], state["2.bias"]))
    return np.column_stack([np.zeros(len(x)), torch.stack(preds).mean(0).numpy()])


def crossfit(groups, obs, scores, seed):
    fold = folds(groups, seed)
    pred = np.empty_like(scores)
    for i in range(5):
        test = fold == i
        fit = fit_value(obs[~test], scores[~test], seed + 10 * i)
        pred[test] = predict_value(fit, obs[test])
    return pred


def distill(model, arm, seed, folder):
    ids, short, long, x, u, valid, anchor = dataset("teach")
    if arm == "value":
        initial = x[:, 0, 0]
        scores = crossfit(ids.get_level_values("seed"), initial, long, seed)
        torch.save(fit_value(initial, long, seed + 50), folder / "teacher.pt")
    else:
        scores = short if arm == "short" else long
    selected = choose(scores)
    rows = np.arange(len(ids))
    keep = valid[rows, selected]
    obs = torch.tensor(x[rows, selected][keep])
    act = torch.tensor(u[rows, selected][keep])
    anchors = torch.tensor(anchor)
    policy = model.policy

    def mu(a):
        return policy.get_distribution(a).distribution.mean

    with torch.no_grad():
        old = mu(anchors)
        base = mu(obs)
        # Train toward a partial change, preserving saturated parent actions
        # whenever the requested clipped action already agrees.
        target = base + 0.65 * (act - base.clamp(-1, 1))
    opt = torch.optim.Adam(
        [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters()], lr=3e-5
    )
    rng = torch.Generator().manual_seed(seed)
    for _ in range(128):
        i = torch.randint(len(obs), (128,), generator=rng)
        j = torch.randint(len(anchors), (128,), generator=rng)
        loss = (mu(obs[i]) - target[i]).square().mean() + 1.5 * (
            mu(anchors[j]) - old[j]
        ).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        opt.step()
    with torch.no_grad():
        return dict(
            samples=len(obs),
            anchor_rms=float((mu(anchors) - old).square().mean().sqrt()),
            before=float((base - target).square().mean()),
            after=float((mu(obs) - target).square().mean()),
            **{k: int((selected == i).sum()) for i, k in enumerate(OPTIONS)},
        )


def config(arm, seed):
    return dict(
        arm=arm,
        seed=seed,
        steps=STEPS,
        parent=PARENT["sha256"],
        guidance="off",
        source=digest(Path(__file__)),
        generator=digest(Path(__file__).with_name("fork_flights.py")),
        labels=digest(REPORT / "teach.csv"),
    )


def train(job):
    arm, seed = job
    folder = OUT / f"{arm}-{seed}"
    folder.mkdir(exist_ok=True)
    record = folder / "run.json"
    settings = config(arm, seed)
    if record.exists():
        run = json.loads(record.read_text())
        if run["settings"] != settings or digest(folder / "model.zip") != run["sha256"]:
            raise ValueError("Changed training run")
        return
    parent, _ = frozen(PACKAGE)
    vec = make_vec(PARENT["settings"], training=True)
    try:
        model = PPO(
            "MlpPolicy",
            vec,
            n_steps=2048,
            batch_size=256,
            n_epochs=6,
            learning_rate=1e-5,
            gamma=0.995,
            device="cpu",
            seed=seed,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        )
        model.policy.load_state_dict(parent.policy.state_dict())
        stats = {} if arm == "practice" else distill(model, arm, seed, folder)
        model.set_random_seed(seed)
        monitor = Monitor(folder)
        model.learn(total_timesteps=STEPS, callback=monitor)
        assert model.num_timesteps == STEPS and all(
            torch.isfinite(p).all() for p in model.policy.parameters()
        )
        model.save(folder / "model.zip")
        data = dict(
            settings=settings,
            episodes=monitor.episodes,
            exposure=stats,
            sha256=digest(folder / "model.zip"),
        )
        if arm == "value":
            data["teacher"] = digest(folder / "teacher.pt")
        record.write_text(json.dumps(data, indent=2) + "\n")
        print(folder.name, "done", flush=True)
    finally:
        vec.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=study.B.one_thread) as pool:
        list(pool.map(train, [(a, s) for s in SEEDS for a in RECIPES]))
