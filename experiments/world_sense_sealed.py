"""The sensing study's one test on forecast days no pilot has flown (docs/world/sensing/weather.json).

Usage: world_sense_sealed.py rehearse           a few flights on validation days, to check the code
       world_sense_sealed.py freeze --finalist learned   lock weights, code, rule and weather
       world_sense_sealed.py fly                 fly the locked pilots (start several copies to share the work)
       world_sense_sealed.py report              apply the locked rule
"""

import argparse
import json

import numpy as np
import pandas as pd
import world_sense as W
import world_sense_report as R
import world_sense_study as S
from world_frontier_train import parent
from world_les import library
from world_sense_weather import ARCHIVE, DOCS
from world_transfer import digest

from soaring_rl.world import fleet, lift
from soaring_rl.world.policy import load as load_pilot

LOCK = DOCS / "freeze.json"
FIRST, COUNT = 960_000_000, 4096
PANELS = (*S.MAIN, "les", "rough16")
RULE = dict(
    promote="finalist against wide, the present default",
    score="mean finish over the four main panels, gain with a 95% interval above zero",
    panel_loss=1.0,  # points, any main panel
    field_misses=0.25,  # points, any main panel
    speed_loss=2.0,  # km/h on normal tasks both pilots finish
    centring="finalist against control, score gain with a 95% interval above zero",
)


def weights(arm, seed):
    return parent(seed) if arm == "wide" else S.target(arm, seed)


def code():
    files = sorted((S.ROOT / "soaring_rl/world").glob("*.py"))
    names = ("sense", "sense_centre", "sense_study", "sense_report", "sense_sealed", "sense_weather", "les", "train", "transfer", "frontier_train")
    files += [S.ROOT / f"experiments/world_{k}.py" for k in names] + [DOCS / "design.md"]
    # Line endings differ between checkouts, so hash the text.
    return {p.relative_to(S.ROOT).as_posix(): R.hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}


def freeze(finalist):
    pilots = {f"{a}-{s}": digest(weights(a, s)) for a in ("wide", "control", finalist) for s in S.SEEDS}
    lock = dict(finalist=finalist, rule=RULE, first=FIRST, count=COUNT, panels=PANELS, seeds=S.SEEDS, weather=digest(ARCHIVE),
                pilots=pilots, centre=digest(S.OUT / "map.pt"), lift=digest(lift.MODEL), filter=S.FILTER, code=code())  # fmt: skip
    with LOCK.open("x") as out:
        json.dump(lock, out, indent=1)


def check():
    lock = json.loads(LOCK.read_text())
    now = dict(weather=digest(ARCHIVE), centre=digest(S.OUT / "map.pt"), lift=digest(lift.MODEL), filter=S.FILTER, code=code(),
               pilots={k: digest(weights(*k.rsplit("-", 1)[:1], int(k.rsplit("-", 1)[1]))) for k in lock["pilots"]})  # fmt: skip
    changed = [k for k, v in now.items() if lock[k] != v]
    if changed:
        raise ValueError(f"Changed since the freeze: {changed}")
    return lock


def one(arm, seed, panel, seeds, split, volumes):
    if arm == "wide":
        pilot, kw = W.Thinker(load_pilot(parent(seed), "cuda")[0]), S.world("control")
    else:
        pilot, kw = W.load(S.target(arm, seed))[0], S.world(arm)
    kw |= S.PANELS[panel]
    if panel == "les":
        kw["volumes"] = volumes
    return W.fly(W.Flyer(pilot), seeds, split=split, **kw)


def fly(arms, seeds, folder, first, count, split):
    volumes = library("val")
    for s in seeds:
        for panel in PANELS:
            for arm in arms:
                path = folder / f"{panel}--{arm}-{s}.csv"
                lock = S.claim(path)
                if not lock:
                    continue
                try:
                    d = one(arm, s, panel, range(first, first + count), split, volumes)
                    tmp = path.with_suffix(".tmp")
                    d.to_csv(tmp, index=False)
                    tmp.replace(path)
                    print(panel, arm, s, f"finish {100 * (d.outcome == 1).mean():.2f}", flush=True)
                finally:
                    lock.unlink()


def results(folder, finalist, seeds):
    import soaring_rl.world.flight as f

    D = {(p, a, s): R.flights(pd.read_csv(folder / f"{p}--{a}-{s}.csv"), f) for p in PANELS for a in ("wide", "control", finalist) for s in seeds}
    out = dict(finalist=finalist, levels={}, against={})
    for a in ("wide", "control", finalist):
        out["levels"][a] = {p: R.average([R.level(D[p, a, s]) for s in seeds]) for p in PANELS}
    for base in ("wide", "control"):
        score, by = R.score_change([[D[p, finalist, s] for p in S.MAIN] for s in seeds], [[D[p, base, s] for p in S.MAIN] for s in seeds])
        panels = {p: R.change([(D[p, finalist, s], D[p, base, s]) for s in seeds]) for p in PANELS}
        out["against"][base] = dict(score=score, by_seed=dict(zip(map(str, seeds), by, strict=True)), panels=panels)
    w = out["against"]["wide"]
    bad = [] if w["score"][1] > 0 else ["score interval reaches zero"]
    bad += [f"{p} loses {-w['panels'][p]['finish'][0]:.2f}" for p in S.MAIN if w["panels"][p]["finish"][0] < -RULE["panel_loss"]]
    bad += [f"{p} field misses {w['panels'][p]['no_field'][0]:+.2f}" for p in S.MAIN if w["panels"][p]["no_field"][0] > RULE["field_misses"]]
    if w["panels"]["normal"]["speed"][0] < -RULE["speed_loss"]:
        bad.append(f"speed {w['panels']['normal']['speed'][0]:+.2f} km/h")
    return out | dict(promote=not bad, broken=bad, centring_confirmed=out["against"]["control"]["score"][1] > 0)


def show(r):
    for base, c in r["against"].items():
        print(f"\n{r['finalist']} against {base}: score {R.span(c['score'])}, by seed", np.round(list(c["by_seed"].values()), 2))
        for p, v in c["panels"].items():
            a, b = r["levels"][r["finalist"]][p], r["levels"][base][p]
            print(f"{p:13} {b['finish']:6.2f} -> {a['finish']:6.2f}  {R.span(v['finish'])}  speed {R.span(v['speed'])}  missed {R.span(v['no_field'])}")
    print("\npromote:", r["promote"], r["broken"], " centring confirmed:", r["centring_confirmed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("rehearse", "freeze", "fly", "report"))
    p.add_argument("--finalist", default="learned")
    a = p.parse_args()
    if a.stage == "rehearse":
        folder = S.OUT / "rehearsal"
        fly(("wide", "control", a.finalist), (4, 1), folder, 955_900_000, 64, "val")
        show(results(folder, a.finalist, (4, 1)))
    elif a.stage == "freeze":
        freeze(a.finalist)
    else:
        lock = check()
        folder = S.OUT / "flights-sealed"
        if a.stage == "fly":
            fleet.Book._cache = fleet.Book(ARCHIVE)
            fleet._STARTS.clear()
            fly(("wide", "control", lock["finalist"]), S.SEEDS, folder, FIRST, COUNT, "sensing")
        else:
            r = results(folder, lock["finalist"], S.SEEDS)
            show(r)
            (DOCS / "sealed.json").write_text(json.dumps(r, indent=1) + "\n")
