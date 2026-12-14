"""Simulated instrument packets and equal-budget autonomous PPO continuations."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from autonomous import CONFIG, PPO, STACK, frozen
from autonomous import make_vec as original
from cockpit import ARMS, NAMES, WIDTH, Fix, InstrumentsV1, Packet
from full_pilot_train import Monitor
from pilot_panel import PilotPanel
from reserve_train import PACKAGE, PARENT, digest, study

OUT = study.ROOT / "experiments/results/cockpit-study"
REPORT = study.ROOT / "docs/cockpit-study"
SEEDS = (171110000, 171120000, 171130000)
RECIPES = ("practice", *ARMS)
STEPS = 32 * 8192


class SimFeed:
    """Convert the pilot's indicated frame into the same envelope used by recorded flights."""

    def __init__(self, arm):
        self.box = InstrumentsV1(arm)
        self.names = NAMES
        self.override = None
        self.reset()

    def reset(self):
        self.box.reset()
        self.fix = None
        self.ring = None

    def observe(self, f):
        a = f.panel
        t = a.tick
        # A seeded flight-computer setting schedule, independent of the weather.
        if t % 1200 == 0:
            self.ring = float(self.rng.choice((0.0, 0.5, 1.0, 1.5, 2.0, 3.0)))
            self.auto = bool(self.rng.integers(2))
        if self.auto and t % 30 == 0 and self.box.last_turn is not None:
            self.ring = round(self.box.display["mean"], 1)
        packets = [
            Packet("gps", t, t, (a.east, a.north, a.gps_e, a.gps_n)),
            Packet("air", t, t, (a.altitude, a.tas, a.heading, a.bank, a.yaw_rate)),
        ]
        # The baseline already simulates filtered, noisy vario and wind measurements.
        # Lose a burst periodically. The receiver holds then expires each source.
        if not 60 <= t % 180 < 65:
            packets.append(Packet("vario", a.sample_tick, t, (a.gross, a.netto)))
        if t % 2 == 0 and not 103 <= t % 360 < 115:
            packets.append(Packet("wind", a.sample_tick, t, (a.wind_e, a.wind_n)))
        if t % 5 == 0 and not 205 <= t % 900 < 230 and self.override != "missing":
            mc, auto = (
                (self.ring, self.auto) if self.override is None else (float(self.override), False)
            )
            packets.append(Packet("setting", t, t, (mc, int(auto), 1.0, 0.0)))
        if f.clouds:
            packets.append(Packet("cloud", t, t, f.clouds))
        self.fix = Fix(t, f.nav, tuple(packets))
        return self.box.observe(self.fix)


class CockpitPanel(PilotPanel):
    def __init__(self, env, arm):
        super().__init__(env, groups=(), visual=arm == "visual")
        self.pipeline = SimFeed(arm)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (WIDTH,), np.float32)

    def reset(self, *, seed=None, **kwargs):
        if seed is not None or not hasattr(self.pipeline, "rng"):
            self.pipeline.rng = np.random.default_rng(
                np.random.SeedSequence([seed, 4417]) if seed is not None else None
            )
        return super().reset(seed=seed, **kwargs)


def make_vec(arm, level="currhard", sky="shifted", training=False):
    if arm in ("baseline", "practice"):
        return original(PARENT["settings"], level, sky, training)
    args = SimpleNamespace(
        **dict(
            json.loads(CONFIG.read_text()),
            level=level,
            sky_profile=sky,
            obs="pilot",
            speed_guidance="off",
            mission_objective="off",
            frame_stack=STACK,
            instrument_wrapper=partial(CockpitPanel, arm=arm),
        )
    )
    vec = study.run.make_vec(
        args, 4 if training else 1, None, training=training, energy_exchange=True
    )
    raw = vec.venv.venv
    for i, env in enumerate(raw.envs):
        assert isinstance(env, CockpitPanel) and env.pipeline.names == NAMES
        if not training:
            raw.envs[i] = study.AuditedFlight(env, zero_reward=True)
    return vec


def config(arm, seed):
    files = ("cockpit_train", "cockpit", "pilot_inputs", "pilot_panel", "fc_instruments", "run")
    return dict(
        arm=arm,
        seed=seed,
        steps=STEPS,
        frame_stack=STACK,
        channels=list(NAMES) if arm in ARMS else PARENT["settings"]["channels"],
        parent=PARENT["sha256"],
        guidance="off",
        sources={n: digest(Path(__file__).with_name(n + ".py")) for n in files},
    )


def initialize(model, parent):
    state = study.run.widen_obs(parent.policy.state_dict(), model.policy.state_dict(), STACK)
    # The parent's last 25 columns never saw data. Do not transfer any dormant weights.
    for key, w in state.items():
        if w.ndim == 2 and w.shape[1] == STACK * WIDTH:
            w.view(w.shape[0], STACK, WIDTH)[:, :, 63:] = 0
    model.policy.load_state_dict(state)
    test = np.random.default_rng(0).normal(size=(8, STACK, WIDTH)).astype(np.float32)
    old = test[:, :, :88].copy()
    old[:, :, 63:] = 0
    error = np.max(
        abs(
            model.predict(test.reshape(8, -1), deterministic=True)[0]
            - parent.predict(old.reshape(8, -1), deterministic=True)[0]
        )
    )
    assert error < 1e-4
    return float(error)


def train(job):
    arm, seed = job
    folder = OUT / f"{arm}-{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "run.json"
    settings = config(arm, seed)
    if path.exists():
        r = json.loads(path.read_text())
        if r["settings"] != settings or r["sha256"] != digest(folder / "model.zip"):
            raise ValueError("Training inputs changed")
        return
    vec = make_vec(arm, training=True)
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
            seed=seed,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        )
        if arm == "practice":
            model.policy.load_state_dict(parent.policy.state_dict())
            error = 0
        else:
            error = initialize(model, parent)
        model.set_random_seed(seed)
        monitor = Monitor(folder)
        model.learn(total_timesteps=STEPS, callback=monitor)
        assert model.num_timesteps == STEPS and all(
            torch.isfinite(p).all() for p in model.policy.parameters()
        )
        model.save(folder / "model.zip")
        path.write_text(
            json.dumps(
                dict(
                    settings=settings,
                    episodes=monitor.episodes,
                    initial_error=error,
                    sha256=digest(folder / "model.zip"),
                ),
                indent=2,
            )
            + "\n"
        )
        print(folder.name, "done", flush=True)
    finally:
        vec.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=21)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=study.B.one_thread) as pool:
        list(pool.map(train, [(a, s) for s in SEEDS for a in RECIPES]))
