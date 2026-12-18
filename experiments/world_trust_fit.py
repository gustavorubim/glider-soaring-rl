"""Fit independent decision aids. All heads see training dates only."""

import argparse
import json

import numpy as np
import torch
import world_routes as R
import world_trust_policy as A
from world_routes_train import REWARD
from world_trust_collect import OUT


def fit(x, y, hold, risk):
    model = A.head(x.shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    train = torch.as_tensor(x[~hold], device="cuda").reshape(-1, x.shape[-1])
    target = torch.as_tensor(y[~hold], device="cuda", dtype=torch.float32).flatten()
    for epoch in range(12):
        if epoch == 9:
            opt.param_groups[0]["lr"] = 0.0006
        for idx in torch.randperm(len(train), device="cuda").split(4096 if risk else 512):
            error = target[idx] - model(train[idx]).flatten()
            loss = torch.maximum(0.2 * error, -0.8 * error) if risk else error.square()
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()
            opt.step()
    model.cpu().eval()
    with torch.no_grad():
        est = model(torch.from_numpy(x[hold])).squeeze(-1).numpy()
    return dict(width=x.shape[-1], state=model.state_dict()), est


def train(seed):
    torch.manual_seed(4040 + seed)
    with np.load(OUT / f"samples-{seed}.npz") as src:
        data = dict(src)
    hold = data["day"] % 5 == 0
    if not hold.any() or not (~hold).any():
        raise ValueError("Empty date split")
    y, offset = data["y"], data["offset"]
    mean, chance, benefit, cost = A.summary(data["pred"], offset)
    tracks = A.track_features(data["obs"], data["age"], data["coverage"], data["eta"], mean, chance)
    score = benefit - cost
    r, cur, j, _ = A.choices(score, offset)
    utility = y + 1.5 * (y > 1)
    truth = utility.mean(2) + 0.45 * utility.max(2) - cost
    advantage = truth[r, j] - truth[r, cur]
    take = cur != j
    gate, value = fit(
        A.gate_features(tracks, offset, score)[take], advantage[take], hold[take], False
    )
    check = advantage[hold & take]
    lower, q = fit(tracks, y.mean(2), hold, True)
    # Ridge prior for the gain of a 1 km forecast, anchored on fresh exposures.
    fresh = (~hold) & (data["age"] <= 1)
    p, z = mean[fresh, :, 1].astype(float), y[fresh, :, 1].astype(float)
    typical = float(p.mean())
    slope = float(np.mean((p - typical) * (z - typical)) / p.var())
    strength = float(max(0.8, 10 * p.var()))
    prior = [typical, float(np.clip(slope, 0.3, 1.1)), strength]
    pred, actual = mean[hold, :, 1], y[hold, :, 1]
    metrics = dict(
        seed=seed,
        steps=512 * 1024,
        reward=REWARD,
        snapshots=len(y),
        held=int(hold.sum()),
        training_dates=len(np.unique(data["day"][~hold])),
        held_dates=len(np.unique(data["day"][hold])),
        prior=prior,
        proposals=len(check),
        accepted=int((value > 0).sum()),
        original_value=float(check.mean()),
        gated_value=float((check * (value > 0)).mean()),
        q20_coverage=float((y[hold].mean(2) < q).mean()),
        prior_rmse=float(np.sqrt(np.mean((actual - (typical + prior[1] * (pred - typical))) ** 2))),
    )
    path = OUT / f"trust-{seed}.pt"
    path.with_suffix(".json").write_text(json.dumps(metrics, indent=1, allow_nan=False))
    torch.save(dict(confidence=gate, risk=lower, prior=prior, seed=seed), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    print(seed, len(y), metrics["proposals"], metrics["accepted"], metrics["q20_coverage"], prior)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--worker", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(1)
    for s in R.SEEDS[args.worker :: args.workers]:
        if not (OUT / f"trust-{s}.pt").exists():
            train(s)
