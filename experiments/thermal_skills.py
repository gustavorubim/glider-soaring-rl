"""Pilot-only thermal features and matched autonomous PPO continuations."""

import argparse
import json
import math
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from autonomous import PPO, digest, frozen, make_vec, study
from fc_instruments import Vario
from full_pilot_bench import PACKAGE
from full_pilot_train import Monitor
from pilot_inputs import BASE, Performance, base, project
from pilot_panel import declared_polar

OUT = study.ROOT / "experiments/results/thermal-skills"
REPORT = study.ROOT / "docs/thermal-skills"
SEEDS = (141110000, 141120000, 141130000)
STEPS = 32 * 8192
GROUPS = {
    "acquire": (
        "filtered_netto",
        "trend",
        "innovation",
        "lift_run",
        "peak",
        "since_peak",
        "netto_mean",
    ),
    "center": (
        "core_ahead",
        "core_right",
        "orbit_error_ahead",
        "orbit_error_right",
        "core_support",
        "turns",
        "mean_gain",
        "sector_advantage",
    ),
    "depart": (
        "leg_margin",
        "route_margin",
        "glide_feasible",
        "recent_climb",
        "earlier_climb",
        "climb_change",
        "climb_reference",
        "mc_speed",
        "outbound_sin",
        "outbound_cos",
    ),
}
MASKS = {"practice": (), **{k: (k,) for k in GROUPS}, "combined": tuple(GROUPS)}
CHANNELS = BASE + sum(GROUPS.values(), ())
assert len(CHANNELS) == 88
BASE_RUN = json.loads((PACKAGE / "run.json").read_text())
assert not BASE_RUN["settings"]["groups"] and BASE_RUN["settings"]["channels"][:63] == list(BASE)


class ThermalInputs:
    """An alternate layout for the baseline's 25 unused slots, updated at 1 Hz."""

    names = CHANNELS

    def __init__(self, arm):
        self.groups = MASKS[arm]
        self.reset()

    def reset(self):
        self.kf = Vario()
        self.performance = Performance(declared_polar())
        self.lifts = deque(maxlen=16)
        self.history = deque(maxlen=32)
        self.gross = deque(maxlen=48)
        self.drift = 0j
        self.positive = self.tick = 0

    def acquire(self, a):
        if not self.lifts:
            self.kf.w = self.kf.z = a.netto
        lift, trend, _, error = self.kf.update(a.netto)
        self.positive = self.positive + 1 if lift > 0.7 else 0
        self.lifts.appendleft(lift)
        peak = max(self.lifts)
        return (
            lift / 3,
            trend,
            error,
            min(1, self.positive / 10),
            peak / 3,
            self.lifts.index(peak) / 15,
            sum(self.lifts) / len(self.lifts) / 3,
        )

    def center(self, a):
        # Undo estimated drift, associate the lagged netto with a fix two seconds earlier.
        self.drift += complex(a.wind_e, a.wind_n)
        here = complex(a.east, a.north) - self.drift
        fix = self.history[-2][0] if len(self.history) >= 2 else here
        weight = min(4, max(0, a.netto - 0.6)) ** 2
        self.history.append((here, fix, weight, a.yaw_rate, a.gross))
        total = sum(row[2] for row in self.history)
        support = min(1, total / 12)
        offset = sum((p - here) * w for _, p, w, _, _ in self.history) / max(0.1, total)
        ahead, right = project(offset.real, offset.imag, a.heading)
        # Signed distance to the centre of the current coordinated turn.
        radius = a.tas / a.yaw_rate if abs(a.yaw_rate) > 0.12 else 0
        confidence = support if radius else 0
        turns = sum(r[3] for r in self.history) / math.tau
        gain = sum(r[4] for r in self.history) / len(self.history)
        return (
            support * ahead / 200,
            support * right / 200,
            confidence * ahead / 100,
            confidence * (right - radius) / 100,
            support,
            turns,
            gain / 3,
            (a.gross - gain) / 3,
        )

    def depart(self, frame):
        mc, _, expected, near, finish, feasible, out_s, out_c, _ = self.performance.read(frame)
        self.gross.appendleft(frame.panel.gross)
        g = list(self.gross)
        recent = sum(g[:16]) / min(16, len(g))
        prior = sum(g[16:]) / (len(g) - 16) if len(g) > 16 else recent
        return (
            math.tanh(near),
            math.tanh(finish),
            feasible,
            recent / 3,
            prior / 3,
            (recent - prior) / 2,
            expected,
            mc,
            out_s,
            out_c,
        )

    def observe(self, frame):
        a = frame.panel
        if a.tick != self.tick or a.sample_tick != a.tick:
            raise ValueError("Expected consecutive live 1 Hz cockpit frames")
        self.tick += 1
        values = list(base(frame))
        for group, names in GROUPS.items():
            if group not in self.groups:
                values.extend([0.0] * len(names))
                continue
            extra = getattr(self, group)(frame if group == "depart" else a)
            assert len(extra) == len(names)
            values.extend(extra)
        x = np.asarray(values, dtype=np.float32)
        if x.shape != (88,) or not np.isfinite(x).all():
            raise ValueError("Bad cockpit frame")
        return x.clip(-10, 10)


def environment(arm, level="currhard", sky="shifted", training=False):
    vec = make_vec(BASE_RUN["settings"], level, sky, training)
    if arm != "baseline":
        for env in vec.venv.venv.envs:
            panel = env if training else env.env
            panel.pipeline = ThermalInputs(arm)
    return vec


def run_id(arm, seed):
    return f"{arm}-{seed}"


def configuration(arm, seed):
    return dict(
        arm=arm,
        groups=list(MASKS[arm]),
        channels=list(CHANNELS),
        seed=seed,
        steps=STEPS,
        parent=BASE_RUN["sha256"],
        speed_guidance="off",
        source=digest(Path(__file__)),
    )


def train(job):
    arm, seed = job
    folder = OUT / run_id(arm, seed)
    folder.mkdir(parents=True, exist_ok=True)
    settings = configuration(arm, seed)
    record = folder / "run.json"
    if record.exists():
        prior = json.loads(record.read_text())
        if prior["settings"] != settings or prior["sha256"] != digest(folder / "model.zip"):
            raise ValueError(f"Changed training run {folder}")
        return
    parent, _ = frozen(PACKAGE)
    vec = environment(arm, training=True)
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
        # Both actor and critic must ignore newly populated slots at initialization.
        with torch.no_grad():
            for net in (
                model.policy.mlp_extractor.policy_net,
                model.policy.mlp_extractor.value_net,
            ):
                net[0].weight.view(-1, 8, 88)[:, :, 63:].zero_()
        check = np.random.default_rng(42).normal(size=(8, 8, 88)).astype("f")
        original = check.copy()
        original[:, :, 63:] = 0
        np.testing.assert_allclose(
            parent.predict(original.reshape(8, -1), deterministic=True)[0],
            model.predict(check.reshape(8, -1), deterministic=True)[0],
            atol=1e-5,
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
                    episodes=monitor.episodes,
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
    p.add_argument("--workers", type=int, default=15)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=study.B.one_thread) as pool:
        list(pool.map(train, [(a, s) for s in SEEDS for a in MASKS]))
