"""Paired PPO fine-tuning from Completion. Only the response to requested bank differs."""

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from types import SimpleNamespace

import roll_study as study
import torch
from phase_bank import PhaseControl
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from soaring_rl.envs.speed_guidance import SpeedGuidance

OUT = study.ROOT / "experiments/results/train-flight"
REPORT = study.ROOT / "docs/train-flight"
SEEDS = (87110000, 87120000, 87130000)
ARMS = ("original", "adaptive")
STEPS = 131072


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def guides(vec):
    raw = vec
    while hasattr(raw, "venv"):
        raw = raw.venv
    for env in raw.envs:
        while not isinstance(env, SpeedGuidance):
            env = env.env
        yield env


class TrainingControl(PhaseControl):
    def step(self, command):
        return self.env.step(self.apply(command, self.guide.final_active))


class Progress(BaseCallback):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.completed = 0

    def _on_step(self):
        self.completed += int(self.locals["dones"].sum())
        if self.num_timesteps % 32768 == 0:
            print(self.folder.name, self.num_timesteps, flush=True)
        return True


def train(job):
    seed, arm = job
    study.B.one_thread()
    parent, config, mode = study.profile("completion")
    settings = dict(
        json.loads(config.read_text()),
        level="currhard",
        sky_profile="shifted",
        speed_guidance=mode,
        seed=seed,
        timesteps=STEPS,
        n_envs=4,
        n_steps=2048,
        n_epochs=6,
        lr=1e-5,
        batch_size=256,
    )
    folder = OUT / f"{seed}-{arm}"
    folder.mkdir(parents=True, exist_ok=True)
    spec = dict(
        parent=digest(parent),
        seed=seed,
        arm=arm,
        steps=STEPS,
        lr=settings["lr"],
        batch_size=settings["batch_size"],
        n_envs=4,
        n_steps=2048,
        n_epochs=6,
        level=settings["level"],
        sky=settings["sky_profile"],
        guidance=mode,
        training_code=digest(study.ROOT / "experiments/flight_train.py"),
        controller=digest(study.ROOT / "experiments/phase_bank.py"),
    )
    dest = folder / "result.json"
    model_path = folder / "model.zip"
    if dest.exists():
        record = json.loads(dest.read_text())
        assert record["spec"] == spec and digest(model_path) == record["sha256"]
        return record
    vec = study.run.make_vec(SimpleNamespace(**settings), 4, None, training=True)
    for guide in guides(vec):
        guide.env = TrainingControl(guide, arm)
    try:
        t0 = time.perf_counter()
        model = PPO(
            "MlpPolicy",
            vec,
            learning_rate=settings["lr"],
            n_steps=2048,
            batch_size=256,
            n_epochs=6,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            device="cpu",
            seed=seed,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        )
        model.policy.load_state_dict(PPO.load(parent, device="cpu").policy.state_dict())
        progress = Progress(folder)
        model.learn(total_timesteps=STEPS, callback=progress)
        assert model.num_timesteps == STEPS
        assert all(torch.isfinite(p).all() for p in model.policy.parameters())
        model.save(model_path)
        record = dict(
            spec=spec,
            sha256=digest(model_path),
            seconds=time.perf_counter() - t0,
            episodes=progress.completed,
            updates=int(model._n_updates),
        )
        dest.write_text(json.dumps(record, indent=2))
        return record
    finally:
        vec.close()


if __name__ == "__main__":
    REPORT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        result = list(pool.map(train, product(SEEDS, ARMS)))
    (REPORT / "training.json").write_text(json.dumps(result, indent=2))
    print("Finished", len(result), "runs", flush=True)
