"""Exploratory, predeclared follow-up to the main cockpit screen. No promotion."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from cockpit_eval import launches
from cockpit_train import (
    CONFIG,
    PACKAGE,
    PPO,
    REPORT,
    SEEDS,
    STEPS,
    CockpitPanel,
    Monitor,
    config,
    digest,
    frozen,
    study,
)
from cockpit_train import OUT as ROOT
from cockpit_uncertainty import ADVANCED, Advanced
from reserve_eval import diagnose
from thermal_eval import Recorder

OUT = ROOT / "uncertainty"
ARMS = ("ekf", "stochastic")
JOBS = tuple((a, s) for s in SEEDS for a in ARMS)


class Panel(CockpitPanel):
    def __init__(self, env, arm):
        super().__init__(env, "visual")
        self.pipeline.box = Advanced(arm == "stochastic")
        self.pipeline.names = ADVANCED
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (len(ADVANCED),), np.float32)


def make(arm, level="currhard", sky="shifted", training=False):
    args = SimpleNamespace(
        **dict(
            json.loads(CONFIG.read_text()),
            level=level,
            sky_profile=sky,
            obs="pilot",
            speed_guidance="off",
            mission_objective="off",
            frame_stack=8,
            instrument_wrapper=partial(Panel, arm=arm),
        )
    )
    vec = study.run.make_vec(
        args, 4 if training else 1, None, training=training, energy_exchange=True
    )
    raw = vec.venv.venv
    if not training:
        raw.envs[0] = study.AuditedFlight(raw.envs[0], zero_reward=True)
    return vec


def settings(arm, seed):
    result = config("visual", seed)
    result.update(arm=arm, channels=list(ADVANCED))
    for p in (Path(__file__), Path(__file__).with_name("cockpit_uncertainty.py")):
        result["sources"][p.name] = digest(p)
    return result


def train(job):
    arm, s = job
    folder = OUT / f"{arm}-{s}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "run.json"
    if path.exists():
        assert frozen(folder)[1] == settings(arm, s)
        return
    vec = make(arm, training=True)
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
        state = study.run.widen_obs(parent.policy.state_dict(), model.policy.state_dict(), 8)
        for w in state.values():
            if w.ndim == 2 and w.shape[1] == 8 * len(ADVANCED):
                w.view(w.shape[0], 8, -1)[:, :, 63:] = 0
        model.policy.load_state_dict(state)
        model.set_random_seed(s)
        monitor = Monitor(folder)
        model.learn(total_timesteps=STEPS, callback=monitor)
        assert model.num_timesteps == STEPS and all(
            torch.isfinite(p).all() for p in model.policy.parameters()
        )
        model.save(folder / "model.zip")
        path.write_text(
            json.dumps(
                dict(
                    settings=settings(arm, s),
                    episodes=monitor.episodes,
                    sha256=digest(folder / "model.zip"),
                ),
                indent=2,
            )
            + "\n"
        )
    finally:
        vec.close()


@lru_cache
def model(arm, s):
    policy, record = frozen(OUT / f"{arm}-{s}")
    assert record == settings(arm, s)
    return policy


@torch.inference_mode()
def score(job):
    stage, arm, s, case = job
    panel, family, level, seed, n = case
    path = OUT / stage / f"{arm}-{s}-{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    actor = model(arm, s)
    vec = make(arm, level, panel)
    raw = vec.venv.venv
    rec = Recorder(raw.envs[0])
    box = raw.envs[0].env.pipeline.box
    raw.envs[0] = rec
    available = different = 0
    try:
        vec.seed(seed)
        x = vec.reset()
        while True:
            stf = box.display["robust"]
            if stf is not None:
                available += 1
                different += int(abs(stf - box.display["stf"]) >= 2)
            x, _, done, (info,) = vec.step(actor.predict(x, deterministic=True)[0])
            if done[0]:
                break
        record = info["audit"]
        log, wp = rec.completed
        metrics = diagnose(log)
        assert (
            len(wp) == n + 2 and record["seconds"] == len(log) - 1 and record["energy_error"] < 1e-6
        )
        assert metrics["circled"] == record["circle_s"]
        row = dict(
            arm=arm,
            train_seed=s,
            panel=panel,
            condition=family,
            level=level,
            seed=seed,
            finish=int(record["outcome"] == "finished"),
            available=available,
            different=different,
            **record,
            **metrics,
        )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row))
        tmp.replace(path)
        return row
    finally:
        vec.close()


def main(workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        list(pool.map(train, JOBS))
        records = []
        for a, s in JOBS:
            folder = OUT / f"{a}-{s}"
            run = json.loads((folder / "run.json").read_text())
            assert run["sha256"] == digest(folder / "model.zip") and run["settings"] == settings(
                a, s
            )
            records.append(run)
        lock = OUT / "lock"
        if lock.exists():
            assert json.loads(lock.read_text()) == records
        lock.write_text(json.dumps(records))
        (REPORT / "extra-weights.json").write_text(json.dumps(records, indent=2) + "\n")
        for stage in ("validation", "test"):
            (OUT / stage).mkdir(exist_ok=True)
            jobs = [(stage, a, s, c) for c in launches(stage) for a, s in JOBS]
            rows = []
            for f in as_completed([pool.submit(score, j) for j in jobs]):
                rows.append(f.result())
                if len(rows) % 150 == 0:
                    print(stage, len(rows), flush=True)
            df = pd.DataFrame(rows).sort_values(["seed", "arm", "train_seed"])
            assert df.groupby("seed").fingerprint.nunique().eq(1).all()
            df.to_csv(REPORT / f"extra-{stage}.csv", index=False)
            print(df.groupby("arm")[["finish", "safe", "score_time"]].mean(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    main(p.parse_args().workers)
