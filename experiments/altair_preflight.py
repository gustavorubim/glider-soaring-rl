"""Extra comparison requested after primary scoring. Decline when no route qualifies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from altair_score import (
    ARMS,
    DOC,
    KEYS,
    OLD,
    OUT,
    REFS,
    ROOT,
    SEEDS,
    baseline_file,
    digest,
    file,
    fly,
    original_jobs,
    original_seeds,
    study,
)
from stride_score import calendar


def select(options):
    """Use only preflight predictions for the two frozen packaged pilots."""
    picks = []
    for km, g in options.groupby("km"):
        assert len(g) == 2 and set(g.name) == {"autonomous", "cockpit"}
        if (g.lower_finish >= 0.50).all() and (g.lower_reserve >= 0.35).all():
            picks.append((g.expected.min(), -int(km)))
    return -max(picks)[1] if picks else 0


def schedule():
    df = pd.read_csv(OLD / "options.csv", dtype={"day": str})
    df = df[df.name.isin(["autonomous", "cockpit"])]
    calendar_rows = calendar("test")
    assert set(df.day) == {r["day"] for r in calendar_rows if r["launch"]}
    rows = []
    for r in calendar_rows:
        day = r["day"]
        km = select(df[df.day == day]) if r["launch"] else 0
        reason = "launch" if km else ("no qualifying distance" if r["launch"] else "weather")
        rows.append(dict(day=day, weather=r["launch"], km=km, decision=reason))
    return pd.DataFrame(rows)


def jobs(choices):
    distances = choices.set_index("day").km.to_dict()
    for p, d, j, c, _, n, _ in original_jobs("reference"):
        if p != "primary" or n != "autonomous" or distances[d] in (0, 60):
            continue
        for name in (*REFS, *ARMS):
            for s in original_seeds(name) if name in REFS else SEEDS:
                yield "planned", d, j, c, distances[d], name, s


def run(workers):
    folder = OUT / "planned"
    folder.mkdir(parents=True, exist_ok=True)
    choices = schedule()
    tasks = list(jobs(choices))
    assert len(tasks) == len(set(tasks)) == 2 * 29 * sum(~choices.km.isin([0, 60]))
    models = {}
    for group in ("controls", "direct"):
        lock = json.loads((DOC / f"{group}.json").read_text())
        models.update(lock["models"])
    files = {}
    for n, s in sorted({t[-2:] for t in tasks}):
        path = baseline_file(n, s) if n in REFS else file(n, s)
        sha = models[f"{n}-{s}"]
        assert digest(path) == sha
        files[n, s] = (path, sha)
    sources = [
        Path(__file__),
        ROOT / "experiments/altair_score.py",
        OLD / "options.csv",
        ROOT / "docs/venture/schedule.json",
        DOC / "controls.json",
        DOC / "direct.json",
    ]
    meta = dict(
        inputs={f.relative_to(ROOT).as_posix(): digest(f) for f in sources},
        models=models,
        jobs=len(tasks),
        dates=choices.to_dict("records"),
    )
    target = DOC / "planned.json"
    if target.exists() and json.loads(target.read_text()) != meta:
        raise ValueError("Preflight inputs changed")
    target.write_text(json.dumps(meta, indent=2) + "\n")
    choices.to_csv(DOC / "schedule.csv", index=False)
    done = []
    pending = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for t in tasks:
            path = folder / ("-".join(map(str, t)) + ".json")
            if path.exists():
                done.append(json.loads(path.read_text()))
            else:
                pending[pool.submit(fly, t, *files[t[-2:]])] = path
        print(len(pending), "forecast tasks pending", flush=True)
        for future in as_completed(pending):
            r = future.result()
            path = pending[future]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, allow_nan=False))
            tmp.replace(path)
            done.append(r)
            if len(done) % 200 == 0:
                print(len(done), flush=True)
    flights = pd.DataFrame(done).sort_values(KEYS)
    assert sorted(tasks) == sorted(flights[KEYS].itertuples(index=False, name=None))
    assert flights.groupby("seed").fingerprint.nunique().eq(1).all()
    flights.to_csv(DOC / "planned.csv", index=False)
    print("Forecast flights", len(flights))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    run(parser.parse_args().workers)
