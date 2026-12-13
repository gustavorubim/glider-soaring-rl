"""Train and compare autonomous PPO pilots with configurable observation groups."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import roll_study as study
import torch
from flight_eval import PANELS
from pilot_inputs import GROUPS, Pipeline
from pilot_panel import PilotPanel, declared_polar
from stable_baselines3 import PPO

OUT = study.ROOT / "experiments/results/autonomous"
PARENT, CONFIG, _ = study.profile("unassisted")
STACK = 8


def groups(label):
    if label == "none":
        return ()
    if label == "all":
        return tuple(GROUPS)
    return Pipeline(declared_polar(), label.split("+")).groups


def spec(label, seed, steps, visual, outages):
    pipeline = Pipeline(declared_polar(), groups(label))
    return dict(
        label=label,
        groups=pipeline.groups,
        channels=pipeline.names,
        frame_stack=STACK,
        visual=visual,
        outages=outages,
        seed=seed,
        steps=steps,
        parent=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
        speed_guidance="off",
        sources={
            f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in (
                "autonomous.py",
                "pilot_panel.py",
                "pilot_inputs.py",
                "fc_instruments.py",
                "run.py",
            )
        },
    )


def make_vec(settings, level="currhard", sky="shifted", training=False):
    args = SimpleNamespace(
        **dict(
            json.loads(CONFIG.read_text()),
            level=level,
            sky_profile=sky,
            obs="pilot",
            speed_guidance="off",
            mission_objective="off",
            frame_stack=STACK,
            instrument_wrapper=partial(
                PilotPanel,
                groups=settings["groups"],
                visual=settings["visual"],
                outages=settings["outages"],
            ),
        )
    )
    vec = study.run.make_vec(
        args, 4 if training else 1, None, training=training, energy_exchange=True
    )
    raw = vec.venv.venv
    for i, panel in enumerate(raw.envs):
        if not isinstance(panel, PilotPanel) or tuple(settings["channels"]) != panel.pipeline.names:
            raise ValueError("Checkpoint and observation schema do not match")
        if not training:
            raw.envs[i] = study.AuditedFlight(panel, zero_reward=True)
    return vec


def train(job):
    folder, settings = job
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "run.json"
    path = folder / "model.zip"
    if record.exists():
        old = json.loads(record.read_text())
        if old["settings"] != json.loads(json.dumps(settings)) or old["sha256"] != digest(path):
            raise ValueError(f"Different saved run in {folder}, choose a new name")
        return folder
    vec = make_vec(settings, training=True)
    try:
        parent = PPO.load(PARENT, device="cpu")
        model = PPO(
            "MlpPolicy",
            vec,
            n_steps=2048,
            batch_size=256,
            n_epochs=6,
            learning_rate=1e-5,
            gamma=0.995,
            device="cpu",
            seed=settings["seed"],
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        )
        model.policy.load_state_dict(
            study.run.widen_obs(parent.policy.state_dict(), model.policy.state_dict(), STACK)
        )
        x = np.random.default_rng(1).normal(size=(32, STACK, len(settings["channels"]))).astype("f")
        delta = float(
            np.max(
                abs(
                    parent.predict(x[:, :, :63].reshape(32, -1), deterministic=True)[0]
                    - model.predict(x.reshape(32, -1), deterministic=True)[0]
                )
            )
        )
        assert delta < 1e-4
        model.learn(total_timesteps=settings["steps"])
        assert model.num_timesteps == settings["steps"] and all(
            torch.isfinite(p).all() for p in model.policy.parameters()
        )
        model.save(path)
        record.write_text(
            json.dumps(dict(settings=settings, sha256=digest(path), initial_error=delta), indent=2)
        )
        print("Trained", folder.name, flush=True)
        return folder
    finally:
        vec.close()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache
def frozen(folder):
    run = json.loads((folder / "run.json").read_text())
    weights = folder / "model.zip"
    if digest(weights) != run["sha256"]:
        raise ValueError("Checkpoint mismatch")
    return PPO.load(weights, device="cpu"), run["settings"]


def flight(job):
    folder, panel, case = job
    model, settings = frozen(folder)
    family, seed, n = case
    vec = make_vec(settings, PANELS[panel][1][family], panel)
    try:
        vec.seed(seed)
        obs = vec.reset()
        assert len(vec.venv.venv.envs[0].unwrapped.task.waypoints) == n + 2
        steps = 0
        while True:
            action = model.predict(obs, deterministic=True)[0]
            obs, _, done, (info,) = vec.step(action)
            steps += 1
            if done[0]:
                break
        row = info["audit"]
        assert steps == row["seconds"]
        return dict(
            variant=settings["label"],
            train_seed=settings["seed"],
            panel=panel,
            family=family,
            seed=seed,
            policy_steps=steps,
            **row,
        )
    finally:
        vec.close()


def evaluate(root, folders, base, count, workers):
    jobs = [
        (folder, p, case)
        for i, p in enumerate(PANELS)
        for case in study.launches(base + i * 1000000, count, PANELS[p][1])
        for folder in folders
    ]
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        df = pd.DataFrame(pool.map(flight, jobs))
    assert df.groupby("seed").fingerprint.nunique().max() == 1
    df["finish"] = (df.outcome == "finished").astype(int)
    df["landout"] = (df.outcome == "landed_out").astype(int)
    df["timeout"] = (df.outcome == "timeout").astype(int)
    df["circle_fraction"] = df.circle_s / df.seconds
    df.to_csv(root / f"flights-{base}-{count}.csv", index=False)
    print(
        df.groupby(["variant", "train_seed"])[
            ["finish", "safe", "landout", "timeout", "score_time"]
        ].mean()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "evaluate", "compare"])
    p.add_argument("--name", required=True)
    p.add_argument(
        "--groups",
        nargs="+",
        default=["none", "all"],
        help="none, all, or + joined names: " + ", ".join(GROUPS),
    )
    p.add_argument("--steps", type=int, default=65536)
    p.add_argument("--seeds", type=int, nargs="+", default=[121110000, 121120000, 121130000])
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--base", type=int, default=122110000)
    p.add_argument("--per-family", type=int, default=1)
    p.add_argument("--no-visual", action="store_true")
    p.add_argument("--outages", action="store_true")
    a = p.parse_args()
    if (
        not a.name
        or Path(a.name).name != a.name
        or a.name == ".."
        or a.steps <= 0
        or a.steps % 8192
        or min(a.workers, a.per_family) < 1
        or len(set(a.seeds)) != len(a.seeds)
    ):
        p.error("Use a run name, positive counts, distinct seeds and steps in multiples of 8192")
    if len(set(groups(label) for label in a.groups)) != len(a.groups):
        p.error("Duplicate masks")
    root = OUT / a.name
    jobs = [
        (root / f"{s}-{label}", spec(label, s, a.steps, not a.no_visual, a.outages))
        for s in a.seeds
        for label in a.groups
    ]
    folders = [folder for folder, _ in jobs]
    if a.mode != "evaluate":
        with ProcessPoolExecutor(
            max_workers=min(a.workers, len(jobs)), initializer=study.B.one_thread
        ) as pool:
            folders = list(pool.map(train, jobs))
    if a.mode != "train":
        evaluate(root, folders, a.base, a.per_family, a.workers)


if __name__ == "__main__":
    main()
