"""Relearn the two-horizon map from delayed scans and estimate usable-cell probability."""

import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F
from world_frontier_weather import ARCHIVE, DOCS
from world_les import library
from world_lift import turn
from world_tools import Classic
from world_transfer import ROOT, SEEDS, digest

from soaring_rl.world import fleet, lift

OUT = ROOT / "experiments/results/world/frontier"
THRESHOLD = 0.15
STEPS = 1600
MIX = (0.0, 0.5, 1.0, 0.5)


def collect(split, start, blocks, with_les):
    """1,024 flights per snapshot. Map truth is read only after the controller has acted."""
    path = OUT / (split + ".npz")
    if path.exists():
        return
    volumes = library("train") if with_les else None
    flt = fleet.Fleet(
        1024,
        seed=start,
        split=split,
        reward=dict(fleet.REWARD),
        volumes=volumes,
        les=0.15 if with_les else 0.0,
        shift=MIX,
    )
    x, y, conditions = [], [], []
    pilot = Classic(use_map=False)
    for k in range(blocks):
        for _ in range(24):
            flt.step(*pilot(flt.observe(), flt))
            flt.finish()
        flt.look(truth=True)
        x.append(flt.maps.astype(np.float16))
        y.append(flt.truth.astype(np.float16))
        conditions.extend(r["condition"] for r in flt.names)
        if k % 8 == 0:
            print(split, k + 1, "of", blocks, flush=True)
    with path.with_suffix(".tmp").open("wb") as fp:
        np.savez(fp, x=np.concatenate(x), y=np.concatenate(y), condition=conditions)
    path.with_suffix(".tmp").replace(path)


def net():
    m = lift.load(device="cpu").model
    head = torch.nn.Conv2d(m.width, 4, 1)
    with torch.no_grad():
        head.weight[:2].copy_(m.out.weight)
        head.bias[:2].copy_(m.out.bias)
        head.bias[2:].fill_(-1.5)
    m.out = head
    return m


def filename(seed):
    return OUT / f"map-{seed}.pt"


def estimator(path, device="cuda"):
    model = net()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["weights"])
    return Probability(model, device)


class Probability(lift.Estimator):
    """Expose a conservative estimate at the same locations as the existing map."""

    def __call__(self, fleet, due=slice(None)):
        v = self.maps(fleet.maps[due])
        prob = v[:, 2:].sigmoid()
        return (v[:, :2] - 0.15 * (prob * (1 - prob)).sqrt()).clamp_min(0).cpu().numpy()


def fit_all():
    data = np.load(OUT / "train.npz")
    x = torch.from_numpy(data["x"]).cuda()
    y = torch.from_numpy(data["y"]).cuda()
    for seed in SEEDS:
        path = filename(seed)
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["seed"] != seed or saved["steps"] != STEPS or saved["threshold"] != THRESHOLD:
                raise ValueError(path)
            continue
        torch.manual_seed(seed + 80)
        m = net().cuda().train()
        opt = torch.optim.AdamW(m.parameters(), lr=0.001)
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.001, total_steps=STEPS)
        for k in range(STEPS):
            i = torch.randint(len(x), (192,), device="cuda")
            a, b = turn(
                x[i].float(), y[i].float(), int(torch.randint(4, ())), bool(torch.randint(2, ()))
            )
            out = m(a)
            loss = F.mse_loss(
                out[:, :2], torch.log1p(b / 0.3)
            ) + 0.25 * F.binary_cross_entropy_with_logits(out[:, 2:], (b >= THRESHOLD).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if (k + 1) % 400 == 0:
                print("map", seed, k + 1, round(loss.item(), 5), flush=True)
        torch.save(
            dict(seed=seed, steps=STEPS, threshold=THRESHOLD, weights=m.cpu().state_dict()),
            path.with_suffix(".tmp"),
        )
        path.with_suffix(".tmp").replace(path)


def bins(pred):
    return np.clip((pred * 40).astype(int), 0, 80)


def lookup():
    """Calibrate the old regression map as an event predictor using training examples only."""
    with np.load(OUT / "train.npz") as d:
        x, y = d["x"][:4096], d["y"][:4096].astype(float)
    z = bins(lift.load().maps(x).cpu().numpy())
    rates = []
    for h in (0, 1):
        n = np.bincount(z[:, h].ravel(), minlength=81)
        hits = np.bincount(z[:, h].ravel(), weights=(y[:, h].ravel() >= THRESHOLD), minlength=81)
        support = np.flatnonzero(n >= 100)
        rates.append(np.interp(np.arange(81), support, hits[support] / n[support]))
    return rates


def metrics(p, y, v):
    yes = (y >= THRESHOLD).astype(float)
    bins = np.minimum((p * 10).astype(int), 9)
    error = sum(abs((p[bins == k] - yes[bins == k]).sum()) for k in range(10)) / yes.size
    order = v.reshape(len(y), -1).argsort(axis=1)[:, -29:]
    return dict(
        prevalence=yes.mean(),
        brier=((p - yes) ** 2).mean(),
        ece=error,
        top5=float(np.take_along_axis(y.reshape(len(y), -1), order, axis=1).mean()),
    )


def score(split):
    old = lookup()
    with np.load(OUT / (split + ".npz")) as d:
        x, y, c = d["x"], d["y"].astype(np.float32), d["condition"]
    rows = []
    for s in (0, *SEEDS):
        est = estimator(filename(s)) if s else lift.load()
        raw = est.maps(x)
        for h in (0, 1):
            pred = raw[:, h].cpu().numpy()
            p = raw[:, 2 + h].sigmoid().cpu().numpy() if s else old[h][bins(pred)]
            rank = np.maximum(pred - 0.15 * np.sqrt(p * (1 - p)), 0) if s else pred
            for cond in ["all", *np.unique(c)]:
                sel = c == cond if cond != "all" else np.ones(len(c), bool)
                stats = metrics(p[sel], y[sel, h], rank[sel])
                rows.append(dict(seed=s, horizon=h * 10, condition=cond, n=int(sel.sum()), **stats))
            print(s, h, rows[-len(np.unique(c)) - 1], flush=True)
    DOCS.mkdir(exist_ok=True, parents=True)
    (DOCS / (split + "-map.json")).write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "confirm"])
    a = p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "fit":
        collect("train", 610000000, 48, True)
        collect("val", 620000000, 4, False)
        fit_all()
        score("val")
    else:
        lock = json.loads((DOCS / "freeze.json").read_text())
        if digest(ARCHIVE) != lock["weather"] or any(
            digest(filename(s)) != lock["maps"][str(s)] for s in SEEDS
        ):
            raise ValueError("Changed weather or maps")
        fleet.Book._cache = fleet.Book(ARCHIVE)
        fleet._STARTS.clear()
        collect("frontier", 630000000, 4, False)
        score("frontier")
