"""Fit an ordinary actor head using audited full-flight outcomes on training seeds.

Ridge projections of cockpit features define a small search subspace. The resulting
policy uses the original MLP at inference; no outcome, seed or hidden weather is input.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.bench import replay  # noqa: E402
from overnight.lab import measure, paired, save  # noqa: E402


def basis(frames, means):
    if frames.shape[1] != 71:
        raise ValueError("expected the causal-memory pilot interface")
    height = frames[:, 4] * 1000
    short = 3 * frames[:, 63]
    long = 3 * frames[:, 64]
    gross = 3 * frames[:, 65]
    urgency = np.clip((1000 - height) / 750, 0, 1)
    lift = np.clip((short - 0.4) / 1.2, 0, 1)
    bank = frames[:, 8]
    sign = np.tanh(4 * bank)
    cruising = 1 - np.clip(1.7 * np.abs(bank), 0, 1)
    weak = np.clip((0.35 - long) / 0.9, 0, 1) * np.clip((0.1 - gross) / 0.8, 0, 1)
    return np.column_stack(
        (
            np.clip(frames[:, 0] - 0.25 * frames[:, 13], -1, 1) * cruising * (1 - lift),
            sign * lift * urgency,
            frames[:, 69] * frames[:, 70] * urgency,
            -sign * weak,
            -np.clip(means[:, 1], -1, 1) * weak * urgency,
            -lift * urgency,
            -np.clip(frames[:, 12], -1, 1) * cruising,
            np.abs(bank) * lift,
        )
    )


def directions(parent, file):
    arrays = np.load(file)
    X = np.concatenate((arrays["anchors"], arrays["X"]))
    if X.shape[1] != parent.observation_space.shape[0] or X.shape[1] != 284:
        raise ValueError("training features do not match parent")
    # No data from discovery, confirmation or qualification panels is loaded.
    take = np.random.default_rng(6001).choice(len(X), min(len(X), 30000), replace=False)
    X = X[take]
    tensor = torch.from_numpy(X)
    p = parent.policy
    with torch.no_grad():
        h = p.mlp_extractor.forward_actor(p.extract_features(tensor, p.pi_features_extractor))
        a = p.action_net(h).cpu().numpy()
        h = h.cpu().numpy().astype(np.float64)
    y = basis(X[:, -71:], a)
    mu = h.mean(0)
    my = y.mean(0)
    hc = h - mu
    co = np.linalg.solve(hc.T @ hc / len(X) + 0.005 * np.eye(h.shape[1]), hc.T @ (y - my) / len(X))
    bias = my - mu @ co
    return (
        co.T.astype(np.float32),
        bias.astype(np.float32),
        np.sqrt(np.mean((h @ co + bias - y) ** 2, axis=0)),
    )


def train_score(model_path, cfg_path, out, seed_base):
    model = PPO.load(model_path, device="cpu")
    cfg = json.loads(cfg_path.read_text())
    rows = []
    for i, (family, profile) in enumerate(
        (
            ("ordinary", "changing"),
            ("sparse", "changing"),
            ("wind", "changing"),
            ("combined", "changing"),
            ("long", "reference"),
        )
    ):
        group = (
            family + "@" + profile,
            "night:" + family,
            profile,
            list(range(seed_base + i * 10, seed_base + i * 10 + 3)),
        )
        rows.extend(replay(model, cfg, group, "route", True))
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--generations", type=int, default=4)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--score-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.score_only:
        train_score(a.model, a.config, a.out, a.seed)
        return
    if a.data is None:
        p.error("training-only cockpit samples are required")
    a.out.mkdir(parents=True, exist_ok=False)
    model = PPO.load(a.model, device="cpu")
    cfg = json.loads(a.config.read_text())
    coeff, intercept, errors = directions(model, a.data)
    saved_w = model.policy.action_net.weight.detach().clone()
    saved_b = model.policy.action_net.bias.detach().clone()

    def apply(theta, path):
        with torch.no_grad():
            w = saved_w.clone()
            b = saved_b.clone()
            for axis in (0, 1):
                sl = slice(4 * axis, 4 * axis + 4)
                w[axis] += torch.as_tensor((theta[sl] @ coeff[sl]).astype(np.float32))
                b[axis] += float(theta[sl] @ intercept[sl])
            model.policy.action_net.weight.copy_(w)
            model.policy.action_net.bias.copy_(b)
        model.save(path)

    rng = np.random.default_rng(a.seed)
    mu = np.zeros(8)
    std = np.full(8, 0.16)
    history = []
    for gen in range(a.generations):
        vectors = [np.zeros(8), mu.copy()]
        for noise in rng.normal(size=(3, 8)):
            vectors.extend(
                (np.clip(mu + noise * std, -0.40, 0.40), np.clip(mu - noise * std, -0.40, 0.40))
            )
        stage = a.out / f"gen{gen}"
        stage.mkdir()
        for i, t in enumerate(vectors):
            apply(t, stage / f"policy_{i}.zip")
        seed_base = 320000000 + 2000 * a.seed + 100 * gen

        def assess(i):
            with (stage / f"worker_{i}.log").open("w") as f:
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--score-only",
                        "--model",
                        str(stage / f"policy_{i}.zip"),
                        "--config",
                        str(a.config),
                        "--out",
                        str(stage / f"episodes_{i}.csv"),
                        "--seed",
                        str(seed_base),
                    ],
                    stdout=f,
                    stderr=f,
                    check=True,
                )
            with (stage / f"episodes_{i}.csv").open() as f:
                return list(csv.DictReader(f))

        with ThreadPoolExecutor(a.jobs) as pool:
            data = list(pool.map(assess, range(len(vectors))))
        stats = [measure(rs) for rs in data]
        ref = stats[0]
        for rs in data:
            paired(data[0], rs)

        def key(i):
            s = stats[i]
            admissible = (
                s["landouts"] <= ref["landouts"]
                and s["safe"] >= ref["safe"]
                and s["cost"] <= ref["cost"] + 0.02
            )
            return admissible, s["finished"], s["safe"], -s["landouts"], -s["cost"]

        top = sorted(range(len(vectors)), key=key, reverse=True)[:3]
        mat = np.stack([vectors[i] for i in top])
        elite = mat.mean(0)
        mu = 0.3 * mu + 0.7 * elite
        std = np.clip(0.5 * std + 0.5 * mat.std(0), 0.065, 0.20)
        history.append(
            dict(
                generation=gen,
                training_first_seed=seed_base,
                statistics=stats,
                coefficients=[v.tolist() for v in vectors],
                elite=top,
                mean=mu.tolist(),
                std=std.tolist(),
            )
        )
        save(
            a.out / "search.json",
            dict(
                seed=a.seed,
                parent=hashlib.sha256(a.model.read_bytes()).hexdigest(),
                feature_dataset=hashlib.sha256(a.data.read_bytes()).hexdigest(),
                projection_rmse=errors.tolist(),
                generations=history,
            ),
        )
        print(
            "generation",
            gen,
            "training finishes",
            [s["finished"] for s in stats],
            "elites",
            top,
            flush=True,
        )
        apply(mu, a.out / f"mean_{gen + 1}.zip")
    cfg.update(
        name="outcome_search",
        method="audited outcome search in latent actor head",
        search_seed=a.seed,
        parent_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
    )
    save(a.out / "config.json", cfg)


if __name__ == "__main__":
    main()
