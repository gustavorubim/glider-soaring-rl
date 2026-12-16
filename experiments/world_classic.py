"""Tune the conventional pilot by random search on training days.

Usage: world_classic.py <trials> [map]. Writes docs/world/classic.json.
"""

import json
import sys

import numpy as np
from world_tools import Classic, estimator, fly, summary

from soaring_rl.world import fleet
from soaring_rl.world.classic import TUNED

LOW = dict(mc_scale=0.2, mc_min=0.1, enter=0.3, leave=0.3, low=0.15, top=0.75, detour=0.0, spread=0.3, margin=-0.1, bank=0.5, search=0.0)
HIGH = dict(mc_scale=1.1, mc_min=0.9, enter=1.3, leave=1.1, low=0.6, top=1.05, detour=1.2, spread=2.0, margin=0.4, bank=0.85, search=2.0)

if __name__ == "__main__":
    n, use = int(sys.argv[1]), "map" in sys.argv
    est = estimator() if use else None
    rng = np.random.default_rng(3)
    seeds = list(range(910_000_000, 910_001_536))

    def score(p, s):
        r = summary(fly(Classic(p, use), s, n=1536, estimator=est))
        return r.finish + 0.3 * r.reserve - 0.3 * r.crash, r

    best, arg = score(TUNED, seeds)[0], dict(TUNED)
    print("start", round(best, 2), flush=True)
    for k in range(n):
        wide = 0.35 if k < n // 3 else 0.14
        p = {q: float(np.clip(arg[q] + rng.normal() * wide * (HIGH[q] - LOW[q]) * (rng.random() < 0.6), LOW[q], HIGH[q])) for q in LOW}
        v, r = score(p, seeds)
        if v > best:
            best, arg = v, p
            print(k, round(v, 2), r.round(1).to_dict(), {a: round(b, 3) for a, b in p.items()}, flush=True)
    v, r = score(arg, range(911_000_000, 911_004_096))
    print("fresh seeds", round(v, 2), r.round(2).to_dict())
    path = fleet.ROOT / "docs/world/classic.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old["with_map" if use else "without_map"] = dict(params=arg, trials=n, check=r.round(3).to_dict())
    path.write_text(json.dumps(old, indent=1))
