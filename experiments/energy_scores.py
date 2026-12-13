"""Audit traces, first intervention and paired task outcomes with one vote per course."""

import argparse
import json

import numpy as np
import pandas as pd
from energy_control import ARMS, EXTRA
from energy_replay import VERIFIED, inputs
from energy_study import REPORT, protocol
from phase_analysis import compare
from roll_analysis import examine, summarize

PAIRS = [(a, "hybrid") for a in ARMS[1:]] + [
    ("both", "route"),
    ("both", "leave"),
    ("cloud", "both"),
]


def return_count(s, events):
    """Proxy for re-centering locally, using wind estimates rather than simulator core identifiers."""
    p = s["x"] + 1j * s["y"] - np.cumsum(s["wx"] + 1j * s["wy"])
    reentries = 0
    prior = None
    for event in events:
        a, b = event["start"], event["end"]
        center = p[a:b].mean()
        if prior is not None and 15 <= a - prior[0] <= 120 and abs(center - prior[1]) <= 450:
            reentries += 1
        prior = b, center
    return reentries


def audit(z, arm, baseline):
    r, events = examine(z)
    trace = z["trace"]
    s = dict(zip(z["fields"], trace.T, strict=True))
    n = len(trace)
    mode = np.zeros(n, int)
    triggers = 0
    if arm != "hybrid":
        assert z["planning_fields"].tolist() == EXTRA
        plan = dict(zip(EXTRA, z["planning"].T, strict=True))
        mode = plan["mode"].astype(int)
        assert len(mode) == n and np.isin(mode, range(6)).all()
        assert np.array_equal(mode == 2, s["guided"] == 1)
        triggers = int(plan["exit_trigger"].sum())
        assert not np.any((mode == 4) & (s["indicated_alt"] < 350))
        assert not np.any((plan["exit_trigger"] > 0) & (s["indicated_alt"] < 980))
        assert arm == "cloud" or not np.any(mode == 5)
        assert arm != "route" or not triggers
        assert arm != "leave" or not np.any(mode == 4)
        applied = mode >= 3
        assert np.allclose(plan["speed_choice"][applied], s["speed_target"][applied], atol=1e-5)
        assert np.all(abs(s["bank_target"][applied]) <= 39.01)
        first = np.flatnonzero(applied)
        k = int(first[0]) if first.size else n
        assert np.array_equal(trace[:k], baseline[:k])
        if k == n:
            assert len(baseline) == n
        else:
            assert k < len(baseline)
            fields = [
                list(z["fields"]).index(k)
                for k in ("requested_bank", "requested_speed", "netto", "indicated_alt")
            ]
            assert np.array_equal(baseline[k, fields], trace[k, fields])
    else:
        k = n
    r.update(
        first_s=k if k < n else np.nan,
        first_mode=int(mode[k]) if k < n else 0,
        exit_commands=triggers,
        exit_seconds=int(np.isin(mode, [3, 5]).sum()),
        plan_seconds=int((mode == 4).sum()),
        divert_seconds=int((mode == 5).sum()),
        reentries=return_count(s, events),
        speed_kmh=3600 * r["km"] / n if r["finish"] else np.nan,
        turn_pct=100 * r["yaw35_s"] / n,
    )
    return r


def interval(group, values):
    rng = np.random.default_rng(94034)
    ids = np.concatenate(
        [
            rng.choice(v, (20000, len(v)))
            for v in group.groupby(["panel", "family"]).indices.values()
        ],
        axis=1,
    )
    return np.quantile(values[ids].mean(axis=1), [0.025, 0.975])


def contrast(df, label, arm, ref):
    a = df[df.arm == arm].sort_values(["panel", "family", "seed"]).set_index("seed")
    b = df[df.arm == ref].set_index("seed").loc[a.index]
    r = compare(a.reset_index(), b.reset_index(), label, "completion", arm, ref)
    mask = (a.finish * b.finish).astype(bool)
    a, b = a[mask], b[mask]
    if len(a):
        for key, delta in dict(
            time_pct=(a.seconds / b.seconds - 1) * 100,
            yaw35_min=(a.yaw35_s - b.yaw35_s) / 60,
            reentries=a.reentries - b.reentries,
            arrival=a.end_alt - b.end_alt,
            nonpositive=a.nonpositive_s - b.nonpositive_s,
            duration=a.seconds - b.seconds,
        ).items():
            r[key] = delta.mean()
            r[key + "_lo"], r[key + "_hi"] = interval(a, delta.to_numpy())
        r["faster"] = (a.seconds < b.seconds).sum()
        r["slower"] = (a.seconds > b.seconds).sum()
        r["unchanged"] = (a.seconds == b.seconds).sum()
    return r


def save(folder, name, df):
    df.to_csv(folder / f"{name}.csv", index=False, float_format="%.8f")


def score(stage, m):
    assert json.loads((REPORT / f"{stage}-replay.json").read_text())["matched"] == 600
    rows = []
    for panel, plan in m["sets"][stage].items():
        for family, seed, n in plan["starts"]:
            baseline = None
            for arm in ARMS:
                with np.load(VERIFIED / stage / f"{seed}-completion-{arm}.npz") as z:
                    if arm == "hybrid":
                        baseline = z["trace"]
                    row = audit(z, arm, baseline)
                assert (row["seed"], row["arm"], row["family"], row["n_points"]) == (
                    seed,
                    arm,
                    family,
                    n + 2,
                )
                rows.append(dict(panel=panel, **row))
        print(stage, panel, len(rows), "audited", flush=True)
    df = pd.DataFrame(rows)
    assert len(df) == 600 and df.groupby("seed").fingerprint.nunique().eq(1).all()
    assert df.seed.nunique() == 120 and not df.duplicated(["arm", "seed"]).any()
    folder = REPORT / stage
    folder.mkdir(exist_ok=True)
    save(folder, "flights", df)
    groups = pd.concat([df, df.assign(panel="all")])
    summary = summarize(groups, ["panel", "arm"])
    extras = (
        groups.groupby(["panel", "arm"])
        .agg(
            override=("first_s", "count"),
            planned=("plan_seconds", lambda a: (a > 0).sum()),
            departed=("exit_seconds", lambda a: (a > 0).sum()),
            diverted=("divert_seconds", lambda a: (a > 0).sum()),
            mean_return=("reentries", "mean"),
            turn_pct=("turn_pct", "mean"),
        )
        .reset_index()
    )
    summary = summary.merge(extras, on=["panel", "arm"])
    save(folder, "summary", summary)
    families = summarize(df, ["panel", "family", "arm"])
    save(folder, "families", families)
    rows = [
        contrast(block, label, arm, ref)
        for label, block in [("all", df), *df.groupby("panel")]
        for arm, ref in PAIRS
    ]
    save(folder, "paired", pd.DataFrame(rows))
    print(
        summary[summary.panel == "all"][
            [
                "arm",
                "finished",
                "reserve",
                "landouts",
                "timeouts",
                "score_time",
                "reversals_min",
                "override",
                "departed",
                "planned",
                "diverted",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["development", "confirmation", "all"], default="all")
    args = p.parse_args()
    m = inputs()
    assert protocol() == json.loads((VERIFIED / "manifest.json").read_text())
    for name in m["sets"]:
        if args.stage in ("all", name):
            score(name, m)
