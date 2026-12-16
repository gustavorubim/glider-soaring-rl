"""Fly pilots over fixed seeds in the batched world and summarise the results."""

import numpy as np
import pandas as pd
import torch

from soaring_rl.world import fleet
from soaring_rl.world import flight as f
from soaring_rl.world.classic import classic
from soaring_rl.world.policy import plans

NAMES = ("flying", "finished", "field", "crashed", "timeout")


class Network:
    """Wrap a Pilot so it can fly a fleet."""

    def __init__(self, pilot, device="cuda", greedy=True, mask=None):
        self.pilot, self.device, self.greedy = pilot.to(device).eval(), device, greedy
        self.state, self.mask = None, mask

    @torch.no_grad()
    def __call__(self, obs, flt):
        if self.mask is not None:
            obs = obs * self.mask
        x = torch.as_tensor(obs, device=self.device)
        if self.pilot.memory and (self.state is None or len(self.state) != len(x)):
            self.state = torch.zeros(len(x), self.pilot.memory, device=self.device)
        kind, raw, _, self.state = self.pilot.act(x, self.state, greedy=self.greedy)
        return plans(kind.cpu().numpy(), raw.cpu().numpy(), flt)

    def reset(self, ended):
        if self.state is not None:
            self.state[torch.as_tensor(ended, device=self.device)] = 0


class Classic:
    def __init__(self, params=None, use_map=True):
        self.params, self.use_map = params, use_map

    def __call__(self, obs, flt):
        return classic(obs, self.params, self.use_map)

    def reset(self, ended):
        pass


def fly(pilot, seeds, n=2048, reward=None, watch=None, **kw):
    """Fly every seed once. Returns one row per flight, in seed order."""
    seeds = list(seeds)
    flt = fleet.Fleet(min(n, len(seeds)), queue=seeds, reward=reward or dict(fleet.REWARD), **kw)
    rows, total = [], np.zeros(flt.n)
    while any(x is not None for x in flt.names):
        obs = flt.observe()
        kind, act = pilot(obs, flt)
        rew, ended = flt.step(kind, act)
        total += rew
        if watch:
            watch(flt)
        ended = ended.copy()
        for r, i in zip(flt.finish(), np.flatnonzero(ended), strict=True):
            rows.append({**r, "ret": total[i]})
            total[i] = 0.0
        pilot.reset(ended)
    return pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)


def summary(d):
    """Headline numbers for a set of flights."""
    ok = d.outcome == f.FINISHED
    failed = d[~ok & (d.outcome != f.TIMEOUT)]
    return pd.Series(
        dict(
            flights=len(d), finish=100 * ok.mean(), reserve=100 * (ok & (d.low >= f.RESERVE)).mean(),
            field=100 * (d.outcome == f.FIELD).mean(), crash=100 * (d.outcome == f.CRASHED).mean(),
            late=100 * (d.outcome == f.TIMEOUT).mean(), covered=100 * (d.done_km / d.km).mean(),
            kmh=3.6 * 1000 * (d.km[ok] / d.seconds[ok]).mean(), safe=100 * (failed.outcome == f.FIELD).mean() if len(failed) else 100.0,
            ret=d.ret.mean(),
        )
    )  # fmt: skip


def by_condition(d):
    out = d.groupby("condition")[list(d.columns)].apply(summary)
    out.loc["all"] = summary(d)
    return out


def paired(a, b, what="finish", draws=4000):
    """Difference in points between two pilots on the same seeds, with a 95% interval clustered by day."""
    def hit(d):
        ok = d.outcome == f.FINISHED
        return (ok & (d.low >= f.RESERVE) if what == "reserve" else ok).to_numpy(float)

    assert (a.seed.to_numpy() == b.seed.to_numpy()).all()
    diff = pd.Series(100 * (hit(a) - hit(b)))
    day = a.day.astype(str) + a.region
    g = diff.groupby(day.to_numpy()).agg(["sum", "count"]).to_numpy()
    r = np.random.default_rng(0)
    k = r.integers(len(g), size=(draws, len(g)))
    s = g[k].sum(1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def estimator(path=None, device="cuda"):
    """Load the trained lift map as a Fleet estimator."""
    from soaring_rl.world.lift import load

    return load(path, device)


if __name__ == "__main__":
    import sys

    from soaring_rl.world.policy import load as load_pilot

    path = sys.argv[1] if len(sys.argv) > 1 else fleet.ROOT / "models/world/pilot.pt"
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    flown = fly(Network(load_pilot(path)[0]), range(927_000_000, 927_000_000 + count), split="val", estimator=estimator(), every=24)
    print(by_condition(flown).round(1).to_string())
