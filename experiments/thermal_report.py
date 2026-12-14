"""Paired seed and course uncertainty for the thermal skills study."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from thermal_eval import JOBS, freeze, launches, selection
from thermal_skills import MASKS, OUT, REPORT, SEEDS, digest, run_id, study


def summary(g):
    total = g.sum(numeric_only=True)

    def ratio(a, b):
        return total[a] / total[b] if total[b] else np.nan

    return dict(
        starts=len(g),
        finishes=int(total.finish),
        reserve=int(total.safe),
        landouts=int((g.outcome == "landed_out").sum()),
        timeouts=int((g.outcome == "timeout").sum()),
        deadline=g.score_time.mean(),
        low_s=g.low_s.mean(),
        opportunities=int(total.opportunities),
        captures=int(total.captures),
        capture_pct=100 * ratio("captures", "opportunities"),
        circle_s=int(total.circled),
        lift_mps=ratio("lift_sum", "circled"),
        energy_mps=ratio("gain_sum", "circled"),
        exits=int(total.exits),
        weak=int(total.weak),
        quick=int(total.returns),
        weak_pct=100 * ratio("weak", "exits"),
        quick_pct=100 * ratio("returns", "exits"),
        next_minute_m=ratio("progress_m", "exits"),
    )


def tabulate(df, keys):
    return pd.DataFrame([dict(zip(keys, k, strict=True)) | summary(g) for k, g in df.groupby(keys)])


def data(stage):
    df = pd.read_csv(REPORT / f"{stage}.csv")
    expected = {(a, s, p, c, level, x) for a, s in JOBS for p, c, level, x, _ in launches(stage)}
    keys = ["arm", "train_seed", "panel", "condition", "level", "seed"]
    assert len(df) == len(expected) and set(df[keys].itertuples(index=False, name=None)) == expected
    assert df.groupby("seed").fingerprint.nunique().eq(1).all()
    assert (df.energy_error < 1e-6).all() and (df.circled == df.circle_s).all()
    finished = df.outcome == "finished"
    assert df.finish.eq(finished).all() and df.safe.eq(finished & (df.min_alt >= 300)).all()
    assert (df.points[finished] == df.n_points[finished]).all()
    assert df.score_time[~finished].eq(1.0).all()
    return df


def paired(g, arm, reference="baseline", draws=6000):
    """Crossed resampling preserves all launches for a sampled training seed."""
    base = g[g.arm == "baseline"].sort_values(["panel", "condition", "seed"])
    courses = base.seed.to_numpy()

    def align(name, s):
        one = g[(g.arm == name) & (g.train_seed == (s if name != "baseline" else 0))]
        return one.set_index("seed").loc[courses]

    cubes = []
    for s in SEEDS:
        x = align(arm, s)
        y = align(reference, s)
        both = (x.finish * y.finish).to_numpy()
        cubes.append(
            np.stack(
                [
                    100 * (x.finish - y.finish),
                    100 * (x.safe - y.safe),
                    x.score_time - y.score_time,
                    both,
                    both * x.seconds / y.seconds,
                    both * (x.circle_s - y.circle_s) / 60,
                ],
                axis=1,
            )
        )
    z = np.asarray(cubes)
    rng = np.random.default_rng(146110000)
    # Course draws are identical across training replicas. Match practice by training seed.
    sampled = np.concatenate(
        [
            rng.choice(ix, (draws, len(ix)))
            for ix in base.groupby(["panel", "condition"]).indices.values()
        ],
        axis=1,
    )
    seed_draws = rng.integers(0, len(SEEDS), size=(draws, len(SEEDS)))
    boot = np.zeros((draws, z.shape[2]))
    for j in range(len(SEEDS)):
        boot += z[seed_draws[:, j, None], sampled].sum(axis=1)
    avg = z.sum(axis=(0, 1))
    n = len(courses) * len(SEEDS)
    result = dict(
        arm=arm, reference=reference, launches=len(courses), paired_runs=n, shared=int(avg[3])
    )
    for i, k in enumerate(
        ["finish_pp", "reserve_pp", "deadline_delta", None, "time_ratio", "circle_min"]
    ):
        if k is None:
            continue
        result[k] = avg[i] / (n if i < 3 else avg[3]) if i < 3 or avg[3] else np.nan
        sims = boot[:, i] / n if i < 3 else boot[boot[:, 3] > 0, i] / boot[boot[:, 3] > 0, 3]
        result[k + "_lo"], result[k + "_hi"] = (
            np.percentile(sims, [2.5, 97.5]) if len(sims) else (np.nan, np.nan)
        )
    return result


def main():
    valid = data("validation")
    df = data("test")
    pick = json.loads((REPORT / "selection.json").read_text())
    assert pick == {**freeze(), **selection(valid)} and set(df.seed).isdisjoint(valid.seed)
    for file, table, keys in [
        ("validation-seeds", valid, ["arm", "train_seed"]),
        ("overall", df, ["arm"]),
        ("per-seed", df, ["arm", "train_seed"]),
        ("panels", df, ["panel", "arm"]),
        ("conditions", df, ["panel", "condition", "arm"]),
    ]:
        tabulate(table, keys).to_csv(REPORT / f"{file}.csv", index=False)
    stats = []
    for label, g in [("all", df), *df.groupby("panel")]:
        for name in MASKS:
            for ref in ["baseline", "practice"] if name != "practice" else ["baseline"]:
                stats.append(dict(panel=label, **paired(g, name, ref)))
    pd.DataFrame(stats).to_csv(REPORT / "pairs.csv", index=False)
    name = pick["nominee"]
    seed = pick["representatives"][name]
    candidate = df[(df.arm == name) & (df.train_seed == seed)]
    baseline = df[df.arm == "baseline"]
    checks = {}
    for r in stats:
        if r["arm"] != name:
            continue
        if r["panel"] == "all":
            checks["cost_vs_" + r["reference"]] = bool(r["deadline_delta"] < 0)
        elif r["reference"] == "baseline":
            for key, bound in (
                ("finish_pp_lo", -2),
                ("reserve_pp_lo", -2),
                ("time_ratio", 1),
                ("circle_min", 0),
            ):
                checks[r["panel"] + "_" + key] = bool(
                    r[key] > bound if key.endswith("_lo") else r[key] < bound
                )
    for key in ("finish", "safe"):
        checks["representative_" + key] = bool(candidate[key].sum() >= baseline[key].sum())
    assert len(checks) == 12
    decision = dict(nominee=name, train_seed=seed, promote=all(checks.values()), checks=checks)
    (REPORT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(decision)
    training = {
        run_id(a, s): json.loads((OUT / run_id(a, s) / "run.json").read_text())
        for a in MASKS
        for s in SEEDS
    }
    (REPORT / "training.json").write_text(json.dumps(training, indent=2) + "\n")
    m = study.manifest()
    paths = [
        *REPORT.glob("*.csv"),
        *REPORT.glob("*.png"),
        *REPORT.glob("*.gif"),
        *REPORT.glob("*.npz"),
        *[p for p in REPORT.glob("*.json") if p.name != "manifest.json"],
        REPORT / "protocol.md",
        *[
            Path(__file__).with_name(f)
            for f in (
                "thermal_report.py",
                "thermal_departures.py",
                "thermal_skills.py",
                "thermal_eval.py",
                "autonomous.py",
                "pilot_panel.py",
                "pilot_inputs.py",
                "fc_instruments.py",
                "flight_eval.py",
                "phase_study.py",
                "full_pilot_bench.py",
                "full_pilot_train.py",
            )
        ],
        study.ROOT / "models/autonomous_pilot/model.zip",
        study.ROOT / "models/autonomous_pilot/run.json",
    ]
    if Path(__file__).with_name("thermal_visuals.py").exists():
        paths.append(Path(__file__).with_name("thermal_visuals.py"))
    m["hashes"].update({p.relative_to(study.ROOT).as_posix(): digest(p) for p in paths})
    (REPORT / "manifest.json").write_text(
        json.dumps({k: m[k] for k in ("runtime", "device", "threads", "hashes")}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
