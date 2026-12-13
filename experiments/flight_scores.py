"""Reconcile the logged approaches and score crossovers with starts as the sampling unit."""

import json

import numpy as np
import pandas as pd
from flight_eval import CASES, OUT, REPORT, SEEDS, digest, study
from phase_analysis import compare, inspect
from roll_analysis import summarize

GROUPS = ("parent", "retrofit", "standard", "crossover", "adaptive")
CONTRASTS = [(g, "parent") for g in GROUPS[1:]] + [
    ("adaptive", "standard"),
    ("adaptive", "crossover"),
    ("adaptive", "retrofit"),
    ("crossover", "standard"),
]


def group(agent, arm):
    if agent == "completion":
        return "parent" if arm == "original" else "retrofit"
    if agent.endswith("-original"):
        return "standard" if arm == "original" else "crossover"
    assert agent.endswith("-adaptive") and arm == "adaptive"
    return "adaptive"


def identify(frame):
    frame["variant"] = [group(a, b) for a, b in zip(frame.agent, frame.arm, strict=True)]
    frame["run"] = [int(a.split("-")[0]) if a != "completion" else 0 for a in frame.agent]
    return frame


def aggregate(panel, df):
    # Each replication faces the same weather. Average within start before resampling.
    metrics = [
        "finish",
        "safe",
        "score_time",
        "roll_deg_rate",
        "fast_rate",
        "wide_rate",
        "low_s",
        "turn_fraction",
    ]
    starts = df.groupby(["panel", "family", "seed", "variant"])[metrics].mean().unstack("variant")
    assert not starts.isna().any().any()
    rng = np.random.default_rng(94033)
    groups = starts.groupby(level=["panel", "family"]).indices.values()
    draws = np.concatenate([rng.choice(k, (20000, len(k))) for k in groups], axis=1)
    result = []
    for arm, ref in CONTRASTS:
        r = dict(panel=panel, variant=arm, reference=ref, starts=len(starts))
        for k in metrics:
            delta = (starts[k][arm] - starts[k][ref]).to_numpy()
            r[k] = delta.mean()
            r[k + "_lo"], r[k + "_hi"] = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        r["reversal_cut_pct"] = 100 * (
            1 - starts.fast_rate[arm].mean() / starts.fast_rate[ref].mean()
        )
        result.append(r)
    return result


def paired(panel, df):
    for arm, ref in CONTRASTS:
        for run in [0] if arm == "retrofit" else SEEDS:
            a = df[(df.variant == arm) & (df.run == run)]
            b = df[(df.variant == ref) & (df.run == (0 if ref in ("parent", "retrofit") else run))]
            yield compare(a, b, panel, run, arm, ref)


def save(name, table):
    table.to_csv(REPORT / f"{name}.csv", index=False, float_format="%.8f")


def drills():
    for name, count, keys in [
        ("physics", 600, ["radius", "agent", "arm"]),
        ("context", 1056, ["leg", "height", "variant", "run"]),
    ]:
        frame = pd.read_csv(REPORT / f"{name}.csv")
        if name == "context":
            identify(frame)
        assert len(frame) == count
        assert frame.groupby(["leg", "height", "radius", "seed"]).fingerprint.nunique().eq(1).all()
        assert not frame.duplicated([*keys, "seed"]).any()
        table = (
            frame.groupby(keys)
            .agg(
                starts=("seed", "size"),
                captures=("capture", "sum"),
                energy120=("energy120", "mean"),
                circle=("circle", "mean"),
                guide_s=("guided", "mean"),
                aligned=("aligned_end", "sum"),
                exit_after_capture=("exit_after_capture", "sum"),
                late_turn=("turning_last60", "mean"),
                progress=("progress", "mean"),
            )
            .reset_index()
        )
        assert table.starts.eq(24 if name == "context" else 40).all()
        save(name + "-summary", table)


def main():
    m = json.loads((REPORT / "manifest.json").read_text())
    assert m == json.loads((OUT / "manifest.json").read_text())
    training = json.loads((REPORT / "training.json").read_text())
    for path, h in m["hashes"].items():
        if path == "experiments/flight_train.py":
            # The trainer is historical provenance. Scoring uses the frozen weight files.
            assert len(training) == 6 and all(r["spec"]["training_code"] == h for r in training)
            continue
        assert digest(study.ROOT / path) == h, path
    assert m["cases"] == [list(x) for x in CASES]
    rows = []
    for panel, plan in m["panels"].items():
        for family, seed, n in plan["starts"]:
            for agent, arm in CASES:
                r, _ = inspect(OUT / panel / f"{seed}-{agent}-{arm}.npz")
                assert (r["family"], r["n_points"], r["seed"], r["agent"], r["arm"]) == (
                    family,
                    n + 2,
                    seed,
                    agent,
                    arm,
                )
                rows.append(dict(panel=panel, **r))
        print(panel, len(rows), "traces checked", flush=True)
    df = identify(pd.DataFrame(rows))
    assert len(df) == 1320 and df.seed.nunique() == 120
    assert df.groupby("seed").fingerprint.nunique().eq(1).all()
    assert not df.duplicated(["seed", "variant", "run"]).any()
    save("flights", df)
    combined = pd.concat([df, df.assign(panel="all")])
    save("summary", summarize(combined, ["panel", "variant", "run"]))
    save("families", summarize(df, ["panel", "family", "variant", "run"]))
    records, details = [], []
    for label, block in [("all", df), *df.groupby("panel")]:
        records.extend(aggregate(label, block))
        details.extend(paired(label, block))
    save("effects", pd.DataFrame(records))
    save("paired", pd.DataFrame(details).rename(columns={"agent": "run", "arm": "variant"}))
    drills()
    print("All matched scores saved")


if __name__ == "__main__":
    main()
