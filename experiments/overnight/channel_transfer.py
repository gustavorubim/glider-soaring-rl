"""Transfer one learned action channel on training observations while preserving the other action."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import digest, save  # noqa: E402
from overnight.outcome_imitation import project  # noqa: E402


def ridge_adjustment(latent, residual, penalty):
    x = np.asarray(latent, dtype=np.float64)
    y = np.asarray(residual, dtype=np.float64)
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or len(y) < 2
        or not np.isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError("invalid ridge data or penalty")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("non-finite action projection inputs")
    mx = x.mean(axis=0)
    my = y.mean()
    centered = x - mx
    cov = np.einsum("ij,ik->jk", centered, centered, optimize=False) / len(x)
    cov.flat[:: len(cov) + 1] += penalty
    rhs = np.einsum("ij,i->j", centered, y - my, optimize=False) / len(x)
    delta = np.linalg.solve(cov, rhs)
    residual = np.einsum("ij,j->i", cov, delta, optimize=False) - rhs
    if not np.isfinite(delta).all() or np.max(np.abs(residual)) > 1e-9 * max(
        1.0, np.max(np.abs(rhs))
    ):
        raise ValueError("action projection failed the normal-equation check")
    return delta, float(my - np.dot(mx, delta))


def observations(path, seed):
    metadata = json.loads((path.parent / "demonstration_stats.json").read_text())
    if metadata["seed_base"] < 100000000:
        raise ValueError("expected a dedicated training-flight corpus")
    with np.load(path, allow_pickle=False) as f:
        x = f["anchors"]
        idx = np.random.default_rng(seed).choice(len(x), min(8192, len(x)), replace=False)
        return np.asarray(x[idx], dtype=np.float32)


@torch.no_grad()
def features(model, obs):
    view = torch.from_numpy(project(obs, model.observation_space.shape[0]))
    p = model.policy
    latent = p.mlp_extractor.forward_actor(p.extract_features(view, p.pi_features_extractor))
    return latent.numpy(), p.action_net(latent).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("recipient", "donor", "config", "donor-config", "data", "validation-data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--channel", choices=("bank", "pitch"), required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cfg, donor_cfg = [json.loads(z.read_text()) for z in (a.config, a.donor_config)]
    for settings in (cfg, donor_cfg):
        if not (
            settings["obs"] == "ego"
            and settings["frame_stack"] == 4
            and settings["ego_wind"]
            and settings["cloud_map"]
            and settings["wind_frame"] == "course"
        ):
            raise ValueError(
                "action transfer requires identical course-wind and cloud input conventions"
            )
    if a.data.resolve() == a.validation_data.resolve():
        raise ValueError("projection check must use different flights")
    recipient, donor = [PPO.load(z, device="cpu") for z in (a.recipient, a.donor)]
    j = 0 if a.channel == "bank" else 1
    train, test = observations(a.data, 91431), observations(a.validation_data, 91432)
    latent, mu = features(recipient, train)
    _, target = features(donor, train)
    delta, bias = ridge_adjustment(latent, target[:, j] - mu[:, j], 1e-4)
    _, before = features(recipient, test)
    _, desired = features(donor, test)
    head = recipient.policy.action_net
    with torch.no_grad():
        head.weight[j].add_(torch.as_tensor(delta, dtype=head.weight.dtype))
        head.bias[j].add_(bias)
    _, after = features(recipient, test)
    if not np.array_equal(after[:, 1 - j], before[:, 1 - j]):
        raise ValueError("retained channel changed on fixed observations")
    goal = np.clip(desired[:, j], -1, 1)

    def rmse(mu):
        return float(np.sqrt(np.mean((np.clip(mu[:, j], -1, 1) - goal) ** 2)))

    recipient.save(a.out / "model.zip")
    cfg.update(
        name="action_channel_" + a.channel,
        method="one-row action transfer",
        channel=a.channel,
        channel_recipient_sha256=digest(a.recipient),
        channel_donor_sha256=digest(a.donor),
        init_model=str(a.recipient),
    )
    save(a.out / "config.json", cfg)
    save(
        a.out / "projection.json",
        dict(
            channel=a.channel,
            train_samples=len(train),
            validation_samples=len(test),
            train_sha256=digest(a.data),
            validation_sha256=digest(a.validation_data),
            before_rmse=rmse(before),
            after_rmse=rmse(after),
            unchanged_channel_bitwise=True,
            regularization=1e-4,
        ),
    )
    print(a.channel, rmse(before), rmse(after), flush=True)


if __name__ == "__main__":
    main()
