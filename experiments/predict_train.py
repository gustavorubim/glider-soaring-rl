"""Factorial training comparison on a shared causal cockpit."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from cockpit import NAMES
from cockpit_train import (
    PACKAGE,
    PPO,
    STEPS,
    Monitor,
    config,
    digest,
    frozen,
    initialize,
    make_vec,
    study,
)
from predict_data import OUT, REPORT
from torch import nn
from torch.nn import functional as F

ARMS = ("practice", "solver", "predict", "combined")
SEEDS = (195110000, 195120000, 195130000)
JOBS = [(a, s) for s in SEEDS for a in ARMS]


def settings(arm, seed):
    c = config("visual", seed)
    c.update(
        arm=arm,
        teacher=json.loads((OUT / "teach.json").read_text())["sha256"],
        protocol=digest(REPORT / "protocol.md"),
        auxiliary=arm in ("predict", "combined"),
        supervised=arm in ("solver", "combined"),
    )
    for name in ("predict_data", "predict_train"):
        c["sources"][name] = digest(Path(__file__).with_name(name + ".py"))
    return c


def dataset(stage):
    path = OUT / f"{stage}.npz"
    if digest(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
        raise ValueError("Changed teaching or probe archive")
    with np.load(path) as z:
        return tuple(torch.from_numpy(z[k]) for k in ("x", "u", "y", "seed"))


def teacher_targets(x, u):
    last = x[:, -len(NAMES) :]

    def get(name):
        return last[:, NAMES.index(name)]

    mask = (get("bank").abs() < 1 / 6) & (get("height") >= 0.45) & (get("started") > 0.5)
    mask &= (get("setting_valid") > 0.5) & (get("air_valid") > 0.5) & (get("ground") > 0)
    y = u.clone()
    # Command=(TAS-24)/10, with a physical minimum of 20 m/s.
    y[mask, 1] = 0.5 * (u[mask, 1].clamp_min(-0.4) + get("stf")[mask])
    return y, mask


def predictions_loss(p, y):
    valid = torch.isfinite(y[:, 0])
    loss = F.binary_cross_entropy_with_logits(p[:, 3], y[:, 3])
    if valid.any():
        loss = loss + F.binary_cross_entropy_with_logits(p[valid, 0], y[valid, 0])
        loss = loss + F.smooth_l1_loss(p[valid, 1:3], y[valid, 1:3])
    return loss


class Curriculum(Monitor):
    """Train a linear readout on all arms. Only predictive arms backpropagate into the actor."""

    def __init__(self, folder, model, spec, x, u, y):
        super().__init__(folder)
        self.x, self.y = x, y
        self.actor = model.policy.mlp_extractor.policy_net
        self.action = model.policy.action_net
        self.head = nn.Linear(256, 4)
        self.aux = spec["auxiliary"]
        self.rng = torch.Generator().manual_seed(spec["seed"])
        self.losses = []
        self.target, mask = teacher_targets(x, u)
        self.eligible = int(mask.sum())
        self.optim = torch.optim.Adam(
            [
                dict(params=self.head.parameters(), lr=0.002),
                dict(params=self.actor.parameters(), lr=5e-6),
            ]
        )

    def imitate(self):
        opt = torch.optim.Adam([*self.actor.parameters(), *self.action.parameters()], lr=3e-5)
        rng = torch.Generator().manual_seed(self.rng.initial_seed() + 1)
        for _ in range(3):
            for ix in torch.randperm(len(self.x), generator=rng).split(256):
                pred = self.action(self.actor(self.x[ix])).clamp(-1, 1)
                loss = ((pred - self.target[ix]).square() * pred.new_tensor([4.0, 1.0])).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

    def refresh(self):
        # Between PPO updates only. Do not change a policy while collecting its rollout.
        ix = torch.randint(len(self.x), (20 * 256,), generator=self.rng)
        x, y = self.x[ix], self.y[ix]
        with torch.no_grad():
            ref = self.action(self.actor(x))
        losses = []
        for batch in torch.arange(len(ix)).split(256):
            latent = self.actor(x[batch])
            p = self.head(latent if self.aux else latent.detach())
            loss = predictions_loss(p, y[batch])
            losses.append(loss.item())
            if self.aux:
                mean = F.linear(latent, self.action.weight.detach(), self.action.bias.detach())
                loss = loss + 50 * F.mse_loss(mean, ref[batch])
            self.optim.zero_grad(set_to_none=True)
            loss.backward()
            self.optim.step()
        self.losses.append(float(np.mean(losses)))

    def _on_rollout_start(self):
        if self.num_timesteps > 0:
            self.refresh()
        super()._on_rollout_start()

    def _on_training_end(self):
        self.refresh()


def train(job):
    a, s = job
    folder = OUT / f"{a}-{s}"
    folder.mkdir(exist_ok=True)
    path = folder / "run.json"
    spec = settings(a, s)
    if path.exists():
        check(a, s)
        return
    vec = make_vec("visual", training=True)
    try:
        parent, _ = frozen(PACKAGE)
        model = PPO(
            "MlpPolicy",
            vec,
            n_steps=2048,
            batch_size=256,
            n_epochs=6,
            learning_rate=1e-5,
            gamma=0.995,
            device="cpu",
            seed=s,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        )
        initial = initialize(model, parent)
        x, u, y, _ = dataset("teach")
        monitor = Curriculum(folder, model, spec, x, u, y)
        if spec["supervised"]:
            monitor.imitate()
        model.set_random_seed(s)
        model.learn(total_timesteps=STEPS, callback=monitor)
        assert model.num_timesteps == STEPS and len(monitor.losses) == 32
        assert np.isfinite(monitor.losses).all() and all(
            torch.isfinite(p).all() for p in model.policy.parameters()
        )
        model.save(folder / "model.zip")
        torch.save(monitor.head.state_dict(), folder / "head.pt")
        path.write_text(
            json.dumps(
                dict(
                    settings=spec,
                    episodes=monitor.episodes,
                    initial_error=initial,
                    eligible=monitor.eligible,
                    losses=monitor.losses,
                    sha256=digest(folder / "model.zip"),
                    head=digest(folder / "head.pt"),
                ),
                indent=2,
            )
            + "\n"
        )
        print(folder.name, "done", flush=True)
    finally:
        vec.close()


def check(arm, seed):
    folder = OUT / f"{arm}-{seed}"
    record = json.loads((folder / "run.json").read_text())
    if (
        record["settings"] != settings(arm, seed)
        or record["sha256"] != digest(folder / "model.zip")
        or record["head"] != digest(folder / "head.pt")
    ):
        raise ValueError(f"Checkpoint mismatch for {arm}-{seed}")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=study.B.one_thread) as pool:
        list(pool.map(train, JOBS))
