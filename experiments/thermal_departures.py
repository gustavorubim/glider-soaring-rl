"""Secondary sensitivity check for brief interruptions inside a climbing episode."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from thermal_eval import ALT, REMAIN, TAS, circle_runs, fly, launches
from thermal_skills import OUT, REPORT, SEEDS, digest, study

CACHE = OUT / "departures"
GAPS = (15, 30, 60)


def grouped(log, gap):
    episodes = []
    for i, j in circle_runs(log):
        if episodes and i - episodes[-1][1] <= gap:
            episodes[-1] = (episodes[-1][0], j)
        else:
            episodes.append((i, j))
    return episodes


def visits(log, gap):
    """Follow each qualifying departure for two minutes, recording censoring separately."""
    e = log[:, ALT] + log[:, TAS] ** 2 / 19.62
    turns = grouped(log, gap)
    count = observed = quick = late = 0
    progress = duration = gain = 0.0
    for index, (i, j) in enumerate(turns):
        if e[j] - e[i] < 20:
            continue
        count += 1
        duration += j - i
        gain += e[j] - e[i]
        late += int(e[j] <= e[max(i, j - 20)])
        if j + 120 >= len(log):
            continue
        observed += 1
        quick += int(index + 1 < len(turns) and turns[index + 1][0] < j + 120)
        progress += log[j, REMAIN] - log[j + 120, REMAIN]
    return dict(
        gap=gap,
        visits=count,
        eligible=observed,
        restarted=quick,
        weak_tail=late,
        progress_m=float(progress),
        duration_s=float(duration),
        gain_m=float(gain),
    )


def check(job):
    arm, s, c = job
    file = CACHE / f"{arm}-{s}-{c[3]}.json"
    if file.exists():
        return json.loads(file.read_text())
    row, log, _ = fly(arm, s, c)
    data = [
        dict(
            arm=arm,
            train_seed=s,
            seed=c[3],
            fingerprint=row["fingerprint"],
            outcome=row["outcome"],
            seconds=row["seconds"],
            circle_s=row["circle_s"],
            **visits(log, g),
        )
        for g in GAPS
    ]
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(data))
    temp.replace(file)
    return data


def verify():
    runs = pd.read_csv(REPORT / "test.csv")
    df = pd.read_csv(REPORT / "departures.csv")
    keys = ["arm", "train_seed", "seed", "fingerprint", "outcome", "seconds", "circle_s"]
    expected = runs[runs.arm.isin(["baseline", "depart"])]
    assert len(df) == len(GAPS) * len(expected) == 1440
    for gap in GAPS:
        paired = df[df.gap == gap].merge(expected, on=keys, validate="one_to_one")
        assert len(paired) == len(expected)
    sums = df.groupby(["gap", "arm"]).sum(numeric_only=True)
    summary = sums[["visits", "eligible", "restarted", "weak_tail"]].copy()
    summary["return_pct"] = 100 * sums.restarted / sums.eligible
    summary["weak_pct"] = 100 * sums.weak_tail / sums.visits
    summary["next_120_m"] = sums.progress_m / sums.eligible
    summary["mean_s"] = sums.duration_s / sums.visits
    summary["mean_gain"] = sums.gain_m / sums.visits
    summary.to_csv(REPORT / "exit-summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        token = digest(Path(__file__)) + digest(REPORT / "selection.json")
        stamp = CACHE / "lock"
        if stamp.exists() and stamp.read_text() != token:
            raise ValueError("Changed procedure or checkpoint")
        stamp.write_text(token)
        jobs = [
            (a, s, c)
            for c in launches("test")
            for a, s in [("baseline", 0), *[("depart", s) for s in SEEDS]]
        ]
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=study.B.one_thread) as pool:
            for f in as_completed([pool.submit(check, j) for j in jobs]):
                rows.extend(f.result())
                if len(rows) % 300 == 0:
                    print("departure checks", len(rows) // 3, flush=True)
        pd.DataFrame(rows).sort_values(["gap", "arm", "train_seed", "seed"]).to_csv(
            REPORT / "departures.csv", index=False
        )
