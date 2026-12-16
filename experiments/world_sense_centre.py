"""Experiment 1: how well could the autopilot circle, and can a better filter or a small network get there?

Usage: world_sense_centre.py tune    fly the centring settings with an unchanged pilot
       world_sense_centre.py fit     train the learned centre on training skies
       world_sense_centre.py table   summarise the settings flown so far
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import world_sense as W
from torch import nn
from world_frontier_train import parent

from soaring_rl.world import fleet, lift
from soaring_rl.world import flight as f
from soaring_rl.world.policy import load as load_pilot
from soaring_rl.world.policy import plans

OUT = fleet.ROOT / "experiments/results/world/sensing"
FIRST, COUNT = 955_000_000, 4096
PANELS = {
    "normal": {},
    "rough-normal": dict(tune=dict(rough=2.5)),
    "calm-stress": dict(shift=1.0, tune=dict(rough=0.4)),
    "stress": dict(shift=1.0),
}
FROZEN = dict(noise=1e9)  # the filter ignores readings, so only the supplied centre counts
SETTINGS = {
    "today": {},
    "true": dict(centring=FROZEN, centre="true"),
    "true-filter": dict(centre="true"),
    **{f"noise{v}": dict(centring=dict(noise=v)) for v in (0.05, 0.1, 0.6, 1.5, 4.0)},
    **{f"lag{v}": dict(centring=dict(lag=v)) for v in (1.5, 3.0)},
    "noise1.5-lag3": dict(centring=dict(noise=1.5, lag=3.0)),
    "miss1": dict(centring=dict(miss=1.0)),
    "miss3": dict(centring=dict(miss=3.0)),
    "jump2": dict(centring=dict(jump=2.0)),
    "jump6": dict(centring=dict(jump=6.0)),
    "jump6-lag3": dict(centring=dict(jump=6.0, lag=3.0)),
    "miss1-lag1.5": dict(centring=dict(miss=1.0, lag=1.5)),
    "jump2-lag1.5": dict(centring=dict(jump=2.0, lag=1.5)),
    "miss1-jump2": dict(centring=dict(miss=1.0, jump=2.0)),
    "learned": dict(centring=FROZEN, centre="learned"),
    "learned-filter": dict(centre="learned"),
}


class Learned:
    """The small transformer that guesses the best centre from the glider's own recent record."""

    needs_record = True

    def __init__(self, path=None, device="cuda"):
        z = torch.load(path or OUT / "centre.pt", map_location=device, weights_only=True)
        self.net = network().to(device).eval()
        self.net.load_state_dict(z)
        self.device, self.ctx, self.tok = device, None, None

    def push(self, flt, ended):
        m = self.net[0]
        if self.ctx is None:
            self.ctx = m.start(flt.n, self.device)
        gone = torch.zeros(flt.n, dtype=torch.bool, device=self.device)
        gone[torch.as_tensor(ended, device=self.device)] = True
        self.ctx = m.push(torch.as_tensor(record(flt), device=self.device), m.reset(self.ctx, gone))

    @torch.no_grad()
    def __call__(self, flt, due):
        if self.ctx is None:
            return np.zeros((len(due), 3))
        i = torch.as_tensor(due, device=self.device)
        y = self.net[1](self.net[0].embed(self.ctx[0][i], self.ctx[1][i])).cpu().numpy()
        s = flt.st[due]
        # The record is north-up, so "ahead" is north and "right" is east.
        return np.stack((s[:, f.S["gx"]] + 200 * y[:, 1], s[:, f.S["gy"]] + 200 * y[:, 0], 3 * y[:, 2]), 1)


def record(flt):
    """Tokens in a north-up frame, with the cockpit values left out."""
    tok = np.zeros((flt.n, W.TOKEN), np.float32)
    tok[:, : W.RAW] = flt.log.reshape(flt.n, W.RAW)
    tok[:, W.RAW + 1] = 1.0
    return tok


def network():
    return nn.Sequential(W.Window(True), nn.Linear(64, 3))


class Spy:
    """Fly a pilot and note the true lift it circles in, for scoring only."""

    def __init__(self, pilot):
        self.pilot, self.sum, self.n = pilot, 0.0, 0

    def __call__(self, obs, flt):
        s = flt.st
        m = s[:, f.S["mode"]]
        c = ((m == f.LEFT) | (m == f.RIGHT)) & (s[:, f.S["done"]] < 0.5) & (s[:, f.S["mode_t"]] > 60)
        self.sum, self.n = self.sum + s[c, f.S["w_air"]].sum(), self.n + c.sum()
        return self.pilot(obs, flt)

    def reset(self, ended):
        self.pilot.reset(ended)


def centre(name):
    return Learned() if name == "learned" else W.true_centres


def tune(names, panels, seed, worker, workers):
    torch.set_num_threads(1)
    (OUT / "tune").mkdir(parents=True, exist_ok=True)
    est = lift.load()
    for j, (panel, name) in enumerate((p, n) for p in panels for n in names):
        path = OUT / f"tune/{panel}--{name}-{seed}.csv"
        if path.exists() or j % workers != worker:
            continue
        kw = {**PANELS[panel], **SETTINGS[name]}
        if "centre" in kw:
            kw["centre"] = centre(kw["centre"])
        t = time.time()
        spy = Spy(W.Flyer(W.Thinker(load_pilot(parent(seed), "cuda")[0])))
        d = W.fly(spy, range(FIRST, FIRST + COUNT), split="val", estimator=est, every=24, **kw)
        d["circling_lift"] = spy.sum / spy.n
        d.to_csv(path, index=False)
        print(panel, name, seed, f"finish {100 * (d.outcome == 1).mean():.2f} lift {spy.sum / spy.n:.3f} {time.time() - t:.0f}s", flush=True)


def table():
    from world_tools import paired

    rows = []
    for path in sorted((OUT / "tune").glob("*.csv")):
        panel, rest = path.stem.split("--")
        name, seed = rest.rsplit("-", 1)
        base = OUT / f"tune/{panel}--today-{seed}.csv"
        if not base.exists():
            continue
        d, b = pd.read_csv(path), pd.read_csv(base)
        both = (d.outcome == 1) & (b.outcome == 1)
        speed = 3600 * (d.km / d.seconds - b.km / b.seconds)[both].mean()
        diff, lo, hi = paired(d, b)
        rows.append(dict(panel=panel, setting=name, seed=int(seed), finish=100 * (d.outcome == 1).mean(), change=diff, low=lo, high=hi,
                         speed=speed, circling_lift=d.circling_lift[0]))  # fmt: skip
    t = pd.DataFrame(rows).sort_values(["panel", "change"], ascending=[True, False])
    print(t.round(2).to_string(index=False))
    return t


def collect(device="cuda", envs=2048, steps=700, skip=60):
    """Fly training skies with the wide pilots and keep (record, where the best centre really was)."""
    xs, oks, ys = [], [], []
    for seed in (4, 1, 2):
        pilot = load_pilot(parent(seed), device)[0]
        flt = W.Air(envs, seed=1_000_000_000 + 50_000_000 * (60 + seed), reward=dict(fleet.REWARD), split="train", shift=(0.0, 0.5, 1.0, 0.5),
                    estimator=lift.load(), every=24, record=True)  # fmt: skip
        m = network()[0]
        ctx = m.start(envs, device)
        for t in range(steps):
            with torch.no_grad():
                kind, raw, _, _ = pilot.act(torch.as_tensor(flt.observe(), device=device))
            _, ended = flt.step(*plans(kind.cpu().numpy(), raw.cpu().numpy(), flt))
            gone = torch.as_tensor(ended.copy(), device=device)
            flt.finish()
            ctx = m.push(torch.as_tensor(record(flt), device=device), m.reset(ctx, gone))
            mode = flt.st[:, f.S["mode"]]
            due = np.flatnonzero((flt.st[:, f.S["done"]] < 0.5) & ((mode == f.LEFT) | (mode == f.RIGHT)))
            if t < skip or t % 3 or not len(due):
                continue
            c = W.true_centres(flt, due)
            s = flt.st[due]
            xs.append(ctx[0][due].cpu())
            oks.append(ctx[1][due].cpu())
            ys.append(np.stack(((c[:, 0] - s[:, f.S["gx"]]) / 200, (c[:, 1] - s[:, f.S["gy"]]) / 200, c[:, 2] / 3), 1))
        print("collected", seed, sum(map(len, xs)), flush=True)
    return torch.cat(xs), torch.cat(oks), torch.as_tensor(np.concatenate(ys), dtype=torch.float32)


def fit(epochs=12, batch=4096, device="cuda"):
    torch.manual_seed(0)
    np.random.seed(0)
    x, ok, y = collect()
    n = len(x)
    hold = n // 8  # the last pilot's final stretch
    net = network().to(device)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    total, k, log = epochs * ((n - hold) // batch), 0, []

    def error(idx, turn=False):
        a, o, t = x[idx].to(device), ok[idx].to(device), y[idx].to(device)
        if turn:
            # Any compass direction looks the same, so rotate each record and its answer together.
            g = 2 * np.pi * torch.rand(len(a), device=device)
            c, s = torch.cos(g), torch.sin(g)
            a = a.clone()
            a[..., W.RAW], a[..., W.RAW + 1] = s[:, None], c[:, None]
            t = torch.stack((t[:, 0] * s + t[:, 1] * c, t[:, 0] * c - t[:, 1] * s, t[:, 2]), 1)
        else:
            t = torch.stack((t[:, 1], t[:, 0], t[:, 2]), 1)
        p = net[1](net[0].embed(a, o))
        good = (t[:, 2] > 0.1).float()
        miss = torch.linalg.vector_norm(p[:, :2] - t[:, :2], dim=1)
        return (good * nn.functional.smooth_l1_loss(p[:, :2], t[:, :2], reduction="none").sum(1)).mean() + (p[:, 2] - t[:, 2]).abs().mean(), (miss * good).sum() / good.sum()

    for e in range(epochs):
        net.train()
        for idx in torch.randperm(n - hold).split(batch)[:-1]:
            for q in opt.param_groups:
                q["lr"] = 1e-3 * max(0.02, 1 - k / total)
            loss, _ = error(idx, True)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            k += 1
        net.eval()
        with torch.no_grad():
            parts = torch.arange(n - hold, n).split(batch)
            miss = float(np.mean([error(i)[1].item() for i in parts]) * 200)
        log.append(dict(epoch=e, loss=loss.item(), miss_m=miss))
        print(log[-1], flush=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, OUT / "centre.pt")
    (OUT / "centre.json").write_text(json.dumps(dict(samples=n, held_out=hold, log=log), indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("tune", "fit", "table"))
    p.add_argument("--names", nargs="+", default=[k for k in SETTINGS if "learned" not in k])
    p.add_argument("--panels", nargs="+", default=["normal", "rough-normal"])
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "tune":
        tune(a.names, a.panels, a.seed, a.worker, a.workers)
    else:
        {"fit": fit, "table": table}[a.stage]()
