"""Matched, fixed-duration continuation of Completion with Route engaged."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from types import SimpleNamespace

import numpy as np
import roll_study as study
import torch
from energy_control import Planner
from fc_instruments import MASKS, Cockpit
from flight_train import digest, guides
from stable_baselines3 import PPO

OUT = study.ROOT / "experiments/results/computer"
REPORT = study.ROOT / "docs/flight-computer"
SEEDS = [108110000 + 10000 * i for i in range(5)]
STEPS = 65536


class TrainPlanner(Planner):
    def step(self, cmd):
        return self.env.step(self.apply(cmd, self.guide.final_active))


def train(job):
    seed, group = job
    parent, config, mode = study.profile("completion")
    settings = dict(
        json.loads(config.read_text()),
        level="currhard",
        sky_profile="shifted",
        speed_guidance=mode,
        instrument_wrapper=partial(Cockpit, group=group),
        seed=seed,
    )
    folder = OUT / f"{seed}-{group}"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "model.zip"
    file = folder / "result.json"
    if file.exists():
        record = json.loads(file.read_text())
        assert digest(target) == record["sha256"]
        return record
    vec = study.run.make_vec(
        SimpleNamespace(**settings), 4, None, training=True, energy_exchange=True
    )
    for g in guides(vec):
        g.env = TrainPlanner(g, "route")
    old = PPO.load(parent, device="cpu")
    model = PPO(
        "MlpPolicy",
        vec,
        learning_rate=1e-5,
        n_steps=2048,
        batch_size=256,
        n_epochs=6,
        gamma=0.995,
        device="cpu",
        seed=seed,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
    )
    model.policy.load_state_dict(
        study.run.widen_obs(old.policy.state_dict(), model.policy.state_dict(), 8)
    )
    x = np.random.default_rng(123).normal(size=(32, 8, 78)).astype("f")
    delta = float(
        np.max(
            abs(
                model.predict(x.reshape(32, -1), deterministic=True)[0]
                - old.predict(x[:, :, :63].reshape(32, -1), deterministic=True)[0]
            )
        )
    )
    assert delta < 0.0001
    model.learn(total_timesteps=STEPS)
    assert model.num_timesteps == STEPS and all(
        torch.isfinite(p).all() for p in model.policy.parameters()
    )
    vec.close()
    model.save(target)
    record = dict(
        group=group,
        seed=seed,
        steps=STEPS,
        initial_error=delta,
        parent=digest(parent),
        sha256=digest(target),
    )
    file.write_text(json.dumps(record))
    print(seed, group, "finished", flush=True)
    return record


if __name__ == "__main__":
    jobs = list(product(SEEDS[:3], MASKS))
    if len(sys.argv) > 1:
        jobs += list(product(SEEDS[3:], sys.argv[1:]))
    REPORT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=15, initializer=study.B.one_thread) as pool:
        records = list(pool.map(train, jobs))
    (REPORT / "training.json").write_text(json.dumps(records, indent=2) + "\n")
