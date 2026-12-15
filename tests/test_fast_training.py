"""The faster training path must not change flights, PPO semantics or checkpoints."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from soaring_rl.envs import EgocentricObservationWrapper, SoaringEnv
from soaring_rl.envs import clouds as C
from soaring_rl.rl.fast import FastPPO, FastVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
CUDA = pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
)


def array_map(cues, x, y, heading, wrap):
    """The original array form of cloud_map."""
    dx, dy = cues.x - x, cues.y - y
    if wrap is not None:
        w, h = wrap[2] - wrap[0], wrap[3] - wrap[1]
        dx, dy = (dx + w / 2) % w - w / 2, (dy + h / 2) % h - h / 2
    m = (np.abs(dx) < C._REACH) & (np.abs(dy) < C._REACH)
    dx, dy, s = dx[m], dy[m], cues.s[m]
    sh, ch = np.sin(heading), np.cos(heading)
    fwd, right = dx * sh + dy * ch, dx * ch - dy * sh
    edge = 3 * C.KERNEL_M
    m = (np.abs(right) < C._LAT_REACH) & (fwd > C._F[0] - edge) & (fwd < C._F[-1] + edge)
    if not m.any():
        return np.zeros(C.N_MAP, np.float32)
    fwd, right, s = fwd[m], right[m], s[m]
    wf = np.exp(-((fwd[None] - C._F[:, None]) ** 2) / (2 * C.KERNEL_M**2)) * s[None]
    wl = np.exp(-((right[None] - C._L[:, None]) ** 2) / (2 * C.KERNEL_M**2))
    v = (wf[:, None] * wl[None]).max(axis=2)
    return np.tanh(v / C.SCALE).astype(np.float32).ravel()


def test_compiled_cloud_map_matches_array_form():
    rng = np.random.default_rng(1)
    for k in range(400):
        n, b = int(rng.integers(0, 200)), rng.uniform(8e3, 4e4)
        cues = C.Cues(*rng.uniform(-b, b, (2, n)), rng.lognormal(0, 0.6, n), np.ones(n, bool))
        x, y, heading = rng.uniform(-b, b), rng.uniform(-b, b), rng.uniform(-7, 7)
        wrap = (-b, -b, b, b) if k % 2 else None
        # One unit in the last place allows for another platform's exp.
        np.testing.assert_array_max_ulp(
            C.cloud_map(cues, x, y, heading, wrap), array_map(cues, x, y, heading, wrap), maxulp=1
        )


def envs():
    return [lambda: EgocentricObservationWrapper(SoaringEnv(task_distance_km=5, max_time=40.0))] * 2


def test_vec_env_matches_stock_across_resets():
    a, b = FastVecEnv(envs()), DummyVecEnv(envs())
    a.seed(3)
    b.seed(3)
    np.testing.assert_array_equal(a.reset(), b.reset())
    rng = np.random.default_rng(0)
    history, ends = [], 0
    for _ in range(100):
        act = rng.uniform(-1, 1, (2, 2)).astype(np.float32)
        x, y = a.step(act), b.step(act)
        for p, q in zip(x[:3], y[:3], strict=True):
            np.testing.assert_array_equal(p, q)
        ends += int(x[2].sum())
        history.append((x[3], y[3]))
    assert ends >= 4
    # Compared at the end, so a later step overwriting an earlier info would show.
    for x, y in history:
        np.testing.assert_equal(x, y)


class Freeze(BaseCallback):
    """Freeze the actor, and edit the critic the way run.py's callbacks edit the policy."""

    def _on_training_start(self):
        for p in self.model.policy.mlp_extractor.policy_net.parameters():
            p.requires_grad_(False)

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        with torch.no_grad():
            self.model.policy.value_net.bias.add_(1.0)


def train(cls, device="cpu", callback=None):
    vec = FastVecEnv(envs())
    model = cls("MlpPolicy", vec, n_steps=64, batch_size=32, n_epochs=2, seed=4, device="cpu")
    if cls is FastPPO:
        model.update_on = device
    start = {k: v.clone() for k, v in model.policy.state_dict().items()}
    model.learn(384, callback=callback)
    return model, start


# cpu:0 takes the device-moving path on machines without a GPU.
@pytest.mark.parametrize("device", ["cpu", "cpu:0", CUDA])
def test_ppo_updates_match_stock(device, tmp_path):
    ref, _ = train(PPO, callback=Freeze())
    model, start = train(FastPPO, device, Freeze())
    got, want = model.policy.state_dict(), ref.policy.state_dict()
    for k in want:
        assert got[k].device.type == "cpu"
        if device == "cuda":
            torch.testing.assert_close(got[k], want[k], rtol=0, atol=2e-3)
        else:
            assert torch.equal(got[k], want[k]), k
    assert torch.equal(got["mlp_extractor.policy_net.0.weight"],
                       start["mlp_extractor.policy_net.0.weight"])
    assert got["value_net.bias"] > start["value_net.bias"] + 2
    for state in model.policy.optimizer.state.values():
        assert state["exp_avg"].device.type == "cpu"
    model.save(tmp_path / "model")
    loaded = PPO.load(tmp_path / "model", device="cpu")
    assert not hasattr(loaded, "update_on")
    x = model.observation_space.sample()
    np.testing.assert_array_equal(
        loaded.predict(x, deterministic=True)[0], model.predict(x, deterministic=True)[0]
    )


def test_run_uses_the_fast_path(monkeypatch, tmp_path):
    import json

    import run

    argv = "run.py --name t --algo mlp --obs ego --n-envs 1 --n-steps 64 --batch-size 32 --n-epochs 1"
    argv += f" --timesteps 64 --eval-episodes 1 --eval-every 1000 --update-device cpu --out {tmp_path}"
    monkeypatch.setattr(sys, "argv", argv.split())
    run.main()
    folder = tmp_path / "t/seed0"
    assert json.loads((folder / "config.json").read_text())["update_device"] == "cpu"
    assert PPO.load(folder / "model", device="cpu").num_timesteps == 64
