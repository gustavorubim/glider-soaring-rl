"""Full-duration end-to-end PPO training on simulated pilot observations."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from autonomous import PARENT, PPO, STACK, digest, make_vec, spec, study
from stable_baselines3.common.callbacks import BaseCallback

from soaring_rl.rl.fast import FastPPO, update_device

ROOT = study.ROOT / "experiments/results/full-pilot"
SEED = 130110000
# All budgets end on complete 8192-step rollouts. Final checkpoint follows the final update.
STEPS = 184 * 8192
ARMS = {
    "scratch": ("all", False),
    "instruments": ("all", True),
    "navigation": ("sensors+filter+performance", True),
    "basic": ("none", True),
}


class Monitor(BaseCallback):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.start = time.monotonic()
        self.episodes = 0

    def _on_step(self):
        self.episodes += int(self.locals["dones"].sum())
        return True

    def _on_rollout_start(self):
        n = self.num_timesteps
        if n % 65536 != 0:
            return
        if n in (4 * 65536, 8 * 65536, 16 * 65536):
            self.model.save(self.folder / f"step-{n}.zip")
        line = f"{self.folder.name} {n} {self.episodes} {time.monotonic() - self.start:.1f}"
        with (self.folder / "progress.txt").open("a") as f:
            print(line, file=f)
        print(line, flush=True)


def train(arm):
    label, warm = ARMS[arm]
    settings = spec(label, SEED, STEPS, True, False)
    settings["sources"]["full_pilot_train.py"] = digest(Path(__file__))
    settings["arm"] = arm
    settings["update_device"] = update_device()
    if not warm:
        settings["parent"] = None
    folder = ROOT / arm
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "run.json"
    if record.exists():
        prior = json.loads(record.read_text())
        if prior["settings"] != json.loads(json.dumps(settings)) or prior["sha256"] != digest(
            folder / "model.zip"
        ):
            raise RuntimeError("Incompatible prior run")
        return
    vec = make_vec(settings, training=True)
    try:
        model = FastPPO(
            "MlpPolicy",
            vec,
            n_steps=2048,
            batch_size=256,
            n_epochs=6,
            learning_rate=1e-5 if warm else 1e-4,
            gamma=0.995,
            device="cpu",
            seed=SEED,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        )
        model.update_on = settings["update_device"]
        if warm:
            old = PPO.load(PARENT, device="cpu")
            model.policy.load_state_dict(
                study.run.widen_obs(old.policy.state_dict(), model.policy.state_dict(), STACK)
            )
        monitor = Monitor(folder)
        model.learn(total_timesteps=STEPS, callback=monitor)
        assert model.num_timesteps == STEPS and all(
            torch.isfinite(p).all() for p in model.policy.parameters()
        )
        model.save(folder / "model.zip")
        record.write_text(
            json.dumps(
                dict(
                    settings=settings,
                    sha256=digest(folder / "model.zip"),
                    episodes=monitor.episodes,
                ),
                indent=2,
            )
            + "\n"
        )
        print(arm, "finished", flush=True)
    finally:
        vec.close()


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=len(ARMS), initializer=study.B.one_thread) as pool:
        list(pool.map(train, ARMS))
