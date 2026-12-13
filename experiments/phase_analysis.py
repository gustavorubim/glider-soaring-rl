"""Score full starts and compare matched controls, without pooling development into qualification."""

import json

import numpy as np
import pandas as pd
from phase_bank import BankResponse
from phase_study import OUT, REPORT, protocol, rawfile
from roll_analysis import examine, summarize

MODES = ("glide", "search", "entry", "center", "exit", "waypoint", "guidance")


def reconstruct(s, initial):
    """Replay adaptive decisions from pre-action instrument values, including the last step."""
    a = BankResponse()
    previous = initial[3]
    modes = []
    for i, req in enumerate(s["requested_bank"]):
        if s["guided"][i]:
            a.reset()
            modes.append("guidance")
        else:
            target = a.target(
                req,
                previous,
                s["netto"][i],
                s["indicated_climb"][i],
                s["waypoint_distance"][i],
                s["waypoint"][i],
            )
            assert abs(target - s["bank_target"][i]) < 1e-5
            modes.append(a.mode)
        previous = s["bank"][i]
    return np.asarray(modes)


def inspect(file):
    with np.load(file) as data:
        row, events = examine(data)
        s = dict(zip(data["fields"], data["trace"].T, strict=True))
        free = s["guided"] == 0
        assert np.array_equal(s["speed_target"][free], s["requested_speed"][free])
        if row["arm"] == "adaptive":
            tags = reconstruct(s, data["initial"])
            for mode in MODES:
                row[mode + "_s"] = int((tags == mode).sum())
            assert sum(row[m + "_s"] for m in MODES) == row["seconds"]
        if row["arm"] == "original":
            assert np.array_equal(s["bank_target"][free], s["requested_bank"][free])
        if row["arm"] in ("filter", "light"):
            alpha = 0.5 if row["arm"] == "filter" else 0.75
            eligible = free[1:] & free[:-1]
            predicted = alpha * s["requested_bank"][1:] + (1 - alpha) * s["bank_target"][:-1]
            assert np.allclose(s["bank_target"][1:][eligible], predicted[eligible], atol=1e-5)
        row["speed_kmh"] = 3600 * row["km"] / row["seconds"] if row["finish"] else np.nan
        row["turn_fraction"] = row["yaw35_s"] / row["seconds"]
    return row, events


def compare(a, b, panel, label, arm, ref):
    a = a.sort_values(["panel", "family", "seed"]).set_index("seed")
    b = b.set_index("seed").loc[a.index]
    assert a.index.is_unique and (a.fingerprint == b.fingerprint).all()
    both = (a.finish * b.finish).astype(bool)
    diff = a.finish - b.finish
    rng = np.random.default_rng(94032)
    groups = a.groupby(["panel", "family"]).indices.values()
    ids = np.concatenate([rng.choice(k, (20000, len(k))) for k in groups], axis=1)
    r = dict(
        panel=panel,
        agent=label,
        arm=arm,
        reference=ref,
        starts=len(a),
        won=(diff > 0).sum(),
        lost=(diff < 0).sum(),
        common=both.sum(),
        smoother=(a.roll_deg_rate < b.roll_deg_rate).sum(),
        time_pct=100 * (a.seconds[both] / b.seconds[both] - 1).mean(),
        speed_kmh=(a.speed_kmh - b.speed_kmh)[both].mean(),
        circle_min=(a.circle_s - b.circle_s)[both].mean() / 60,
        height_m=(a.min_alt - b.min_alt)[both].mean(),
        roll_cut_pct=100 * (1 - a.roll_deg_rate.mean() / b.roll_deg_rate.mean()),
        reversal_cut_pct=100 * (1 - a.fast_rate.mean() / b.fast_rate.mean()),
    )
    for width in (25, 35, 45):
        k = f"yaw{width}_s"
        r[f"yaw{width}_min"] = (a[k] - b[k])[both].mean() / 60
    for k in (
        "finish",
        "safe",
        "score_time",
        "low_s",
        "roll_deg_rate",
        "fast_rate",
        "wide_rate",
        "capture",
    ):
        delta = (a[k] - b[k]).to_numpy()
        r[k] = delta.mean()
        r[k + "_lo"], r[k + "_hi"] = np.quantile(delta[ids].mean(axis=1), [0.025, 0.975])
    return r


def pair_table(df):
    records = []
    for panel, g in list(df.groupby("panel")) + [("fresh", df[df.panel != "development"])]:
        if not len(g):
            continue
        for agent, part in g.groupby("agent"):
            for arm, ref in [
                ("adaptive", "original"),
                ("adaptive", "filter"),
                ("filter", "original"),
            ] + ([("light", "original"), ("adaptive", "light")] if panel == "development" else []):
                records.append(
                    compare(part[part.arm == arm], part[part.arm == ref], panel, agent, arm, ref)
                )
        # Compare the alternative pilot to the incumbent on the same starts.
        incumbent = g[(g.agent == "completion") & (g.arm == "original")]
        for arm in ("original", "filter", "adaptive"):
            records.append(
                compare(
                    g[(g.agent == "cruise") & (g.arm == arm)],
                    incumbent,
                    panel,
                    "cruise",
                    arm,
                    "completion-original",
                )
            )
    return pd.DataFrame(records)


def main():
    frozen = (OUT / "manifest.json").read_text()
    assert json.dumps(protocol(), indent=2) == frozen
    m = json.loads(frozen)
    rows = []
    turns = []
    for panel, plan in m["panels"].items():
        for fam, seed, n in plan["starts"]:
            for agent in m["agents"]:
                for arm in plan["arms"]:
                    r, ev = inspect(rawfile(panel, seed, agent, arm))
                    assert (r["family"], r["n_points"], r["seed"], r["agent"], r["arm"]) == (
                        fam,
                        n + 2,
                        seed,
                        agent,
                        arm,
                    )
                    rows.append(dict(panel=panel, **r))
                    turns.extend(ev)
        print(panel, len(rows), "records checked", flush=True)
    df = pd.DataFrame(rows)
    assert df.groupby("seed").fingerprint.nunique().eq(1).all()
    assert not df.duplicated(["seed", "agent", "arm"]).any()
    assert len(df) == 1680
    REPORT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(turns).to_csv(OUT / "turns.csv", index=False)
    fresh = df[df.panel != "development"].copy()
    fresh["panel"] = "fresh"
    summary = summarize(pd.concat([df, fresh]), ["panel", "agent", "arm"])
    paired = pair_table(df)
    for stem, table in [
        ("summary", summary),
        ("flights", df),
        ("paired", paired),
        ("families", summarize(df, ["panel", "family", "agent", "arm"])),
    ]:
        table.to_csv(REPORT / (stem + ".csv"), index=False, float_format="%.8f")
    (REPORT / "manifest.json").write_text(frozen + "\n")
    print(summary.round(3).to_string(index=False))
    print(len(turns), "sustained turns")


if __name__ == "__main__":
    main()
