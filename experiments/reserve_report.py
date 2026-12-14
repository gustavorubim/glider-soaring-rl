"""Rebuild the curriculum scorecards, paired uncertainty and promotion decision."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from reserve_eval import MODELS, check, freeze, selection
from reserve_train import OUT, PACKAGE, RECIPES, REPORT, SEEDS, STEPS, digest, study


def summarize(df, keys):
    rows = []
    for key, g in df.groupby(keys):
        totals = g.sum(numeric_only=True)

        def rate(a, b, scale=100):
            return scale * totals[a] / totals[b] if totals[b] else np.nan

        rows.append(
            dict(zip(keys, key, strict=True))
            | dict(
                starts=len(g),
                finishes=int(totals.finish),
                reserve=int(totals.safe),
                landouts=int((g.outcome == "landed_out").sum()),
                timeouts=int((g.outcome == "timeout").sum()),
                cost=g.score_time.mean(),
                low_s=g.low_s.mean(),
                high_weak_s_h=rate("weak_high_s", "seconds", 3600),
                low_weak_s_h=rate("weak_low_s", "seconds", 3600),
                high_weak_pct=rate("weak_high_s", "above_s"),
                low_weak_pct=rate("weak_low_s", "below_s"),
                weak_groups=int(totals.weak_groups),
                prompt=int(totals.prompt),
                eligible=int(totals.eligible),
                prompt_pct=rate("prompt", "eligible"),
                progress_m=rate("progress_m", "observed", 1),
                breaches=int(totals.breaches),
                observed=int(totals.observed),
                dipped=int(totals.dipped),
                recovered=int(totals.recovered),
                recovery_pct=rate("recovered", "dipped"),
            )
        )
    return pd.DataFrame(rows)


def weights(base, draws):
    # Two independent sets of bootstrap counts cross each sampled seed with each
    # sampled launch. Replicas of the parent share one draw per distinct course.
    rng = np.random.default_rng(156110000)
    n = len(SEEDS)
    repeats = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    courses = np.empty((draws, len(base)), dtype=int)
    for ix in base.groupby(["panel", "condition"]).indices.values():
        courses[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=draws)
    return (repeats[:, :, None] * courses[:, None, :]).reshape(draws, -1).astype(float)


def compare(df, label, draws=6000, arms=tuple(RECIPES)):
    base = df[df.arm == "baseline"].sort_values(["panel", "condition", "seed"])
    courses = base.seed.to_numpy()
    w = weights(base, draws)
    w = np.vstack([np.ones(w.shape[1]), w])
    frames = {}
    for arm in ["baseline", *arms]:
        subs = []
        for s in SEEDS:
            sub = (
                df[(df.arm == arm) & (df.train_seed == (0 if arm == "baseline" else s))]
                .set_index("seed")
                .loc[courses]
            )
            assert (sub.fingerprint.to_numpy() == base.fingerprint.to_numpy()).all()
            subs.append(sub)
        frames[arm] = pd.concat(subs, ignore_index=True)
    comparisons = [(arm, "baseline") for arm in arms]
    if "practice" in arms:
        comparisons.extend((a, "practice") for a in arms if a != "practice")
    if {"staged", "mixed"}.issubset(arms):
        comparisons.append(("staged", "mixed"))
    if "staged" in arms:
        comparisons.extend((a, "staged") for a in ["weak", "reserve", "joint"] if a in arms)
    results = []
    for arm, ref in comparisons:
        x, y = frames[arm], frames[ref]
        both = x.finish * y.finish
        n = len(x)

        def ratio(a, b):
            return np.divide(a, b, out=np.full(len(a), np.nan), where=b != 0)

        def total(column):
            return w @ column.to_numpy()

        den = total(both)

        def diff_rate(field, exposure, scale):
            return scale * (
                ratio(total(x[field]), total(x[exposure]))
                - ratio(total(y[field]), total(y[exposure]))
            )

        metrics = dict(
            finish_pp=total(x.finish - y.finish) * 100 / n,
            reserve_pp=total(x.safe - y.safe) * 100 / n,
            cost=total(x.score_time - y.score_time) / n,
            low_s=total(x.low_s - y.low_s) / n,
            time_ratio=ratio(total(both * x.seconds / y.seconds), den),
            circle_min=ratio(total(both * (x.circle_s - y.circle_s)), den) / 60,
            high_weak_s_h=diff_rate("weak_high_s", "seconds", 3600),
            prompt_pp=diff_rate("prompt", "eligible", 100),
            recovery_pp=diff_rate("recovered", "dipped", 100),
        )
        row = dict(
            panel=label, arm=arm, reference=ref, launches=len(base), pairs=n, shared=int(both.sum())
        )
        for key, values in metrics.items():
            a = np.asarray(values)
            row[key] = a[0]
            valid = a[1:][np.isfinite(a[1:])]
            row[key + "_lo"], row[key + "_hi"] = (
                np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
            )
        results.append(row)
    return results


def decision(df, pick, pairs):
    name = pick["nominee"]
    seed = pick["representatives"][name]
    gates = {}
    for r in pairs:
        if r["arm"] != name:
            continue
        if r["panel"] == "all" and r["reference"] in ("baseline", "practice"):
            gates["cost_vs_" + r["reference"]] = bool(r["cost"] < 0)
        if r["panel"] != "all" and r["reference"] == "baseline":
            for k in ("finish_pp_lo", "reserve_pp_lo", "time_ratio", "circle_min"):
                gates[r["panel"] + "_" + k] = bool(
                    r[k] > -2 if k.endswith("_lo") else r[k] < (1 if k == "time_ratio" else 0)
                )
    for field in ("finish", "safe"):
        candidate = df[(df.arm == name) & (df.train_seed == seed)]
        gates["representative_" + field] = bool(
            candidate[field].sum() >= df[df.arm == "baseline"][field].sum()
        )
    assert len(gates) == 12
    return dict(nominee=name, seed=seed, promote=all(gates.values()), gates=gates)


def manifest():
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
                "reserve_train.py",
                "reserve_eval.py",
                "reserve_report.py",
                "reserve_followup.py",
                "thermal_eval.py",
                "thermal_departures.py",
                "thermal_skills.py",
                "full_pilot_train.py",
                "autonomous.py",
                "pilot_panel.py",
                "pilot_inputs.py",
                "flight_eval.py",
                "phase_study.py",
                "speed_eval.py",
            )
        ],
        PACKAGE / "model.zip",
        PACKAGE / "run.json",
    ]
    visuals = Path(__file__).with_name("reserve_visuals.py")
    if visuals.exists():
        paths.extend(
            [visuals, visuals.with_name("thermal_visuals.py"), visuals.with_name("roll_replays.py")]
        )
    m = study.manifest()
    m["hashes"].update({p.relative_to(study.ROOT).as_posix(): digest(p) for p in paths})
    (REPORT / "manifest.json").write_text(
        json.dumps({k: m[k] for k in ("runtime", "device", "threads", "hashes")}, indent=2) + "\n"
    )


def main():
    valid = pd.read_csv(REPORT / "validation.csv")
    df = pd.read_csv(REPORT / "test.csv")
    check(valid, "validation")
    check(df, "test")
    assert set(df.seed).isdisjoint(valid.seed)
    pick = json.loads((REPORT / "selection.json").read_text())
    assert pick == {**freeze(), **selection(valid)}
    logs = []
    for arm, seed in MODELS[1:]:
        r = json.loads((OUT / f"{arm}-{seed}" / "run.json").read_text())
        info = r["exposure"]
        assert sum(v for k, v in info.items() if k.startswith("steps_")) == STEPS
        logs.append(
            dict(arm=arm, train_seed=seed, sha256=r["sha256"], episodes=r["episodes"], **info)
        )
    pd.DataFrame(logs).fillna(0).to_csv(REPORT / "training.csv", index=False)
    for name, table, keys in [
        ("validation-summary", valid, ["arm"]),
        ("overall", df, ["arm"]),
        ("per-seed", df, ["arm", "train_seed"]),
        ("panels", df, ["panel", "arm"]),
        ("conditions", df, ["panel", "condition", "arm"]),
    ]:
        summarize(table, keys).to_csv(REPORT / f"{name}.csv", index=False)
    pairs = [row for label, g in [("all", df), *df.groupby("panel")] for row in compare(g, label)]
    pd.DataFrame(pairs).to_csv(REPORT / "pairs.csv", index=False)
    result = decision(df, pick, pairs)
    print(result)
    (REPORT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    manifest()


if __name__ == "__main__":
    main()
