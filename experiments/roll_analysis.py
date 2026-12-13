"""Rebuild paired roll-screen tables from logged 1 Hz flights."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "experiments/results/roll-screen"
REPORT = ROOT / "docs/roll-study"


def spans(labels):
    breaks = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return zip(breaks, breaks[1:])


def turning_seconds(turn, window):
    """Seconds covered by windows of >= 270 degrees net yaw, ignoring bank cutoffs."""
    if len(turn) < window:
        return 0
    phase = np.r_[0.0, np.cumsum(turn)]
    qualifying = (abs(phase[window:] - phase[:-window]) >= np.deg2rad(270)).astype(int)
    # Count the union, so overlapping qualifying windows never double count time.
    edges = np.zeros(len(turn) + 1, int)
    edges[:-window] += qualifying
    edges[window:] -= qualifying
    return int((np.cumsum(edges[:-1]) > 0).sum())


def examine(data):
    row = json.loads(str(data["row"]))
    s = dict(zip(data["fields"], data["trace"].T, strict=True))
    initial = data["initial"]
    way = data["waypoints"][s["waypoint"].astype(int)]
    x, y, alt, bank, speed, h = [
        np.r_[initial[j], s[k]] for j, k in enumerate(["x", "y", "alt", "bank", "speed", "heading"])
    ]
    turn = (np.diff(h) + np.pi) % (2 * np.pi) - np.pi
    delta = np.diff(bank)
    free = s["guided"] == 0
    energy = alt + speed**2 / (2 * 9.81)
    direction = np.where((abs(bank[1:]) >= 15) & (abs(turn) > 1e-8), np.sign(turn), 0)
    circles = np.zeros(len(turn), bool)
    events = []
    for a, b in spans(direction):
        if direction[a] == 0:
            continue
        angle = np.degrees(np.abs(turn[a:b]).sum())
        if angle < 270:
            continue
        circles[a:b] = True
        gain = energy[b] - energy[a]
        events.append(
            dict(
                seed=row["seed"],
                agent=row["agent"],
                arm=row["arm"],
                start=a,
                end=b,
                degrees=angle,
                alt_gain=alt[b] - alt[a],
                gain=gain,
                peak_s=a + np.argmax(energy[a : b + 1]),
                exit_heading=np.degrees(h[b]),
                entry_m=alt[a],
                exit_m=alt[b],
                target=int(s["waypoint"][a]),
            )
        )
    assert circles.sum() == row["circle_s"]
    for width in (25, 35, 45):
        row[f"yaw{width}_s"] = turning_seconds(turn, width)
    row["orbits"] = float(np.sum(abs(turn)) / (2 * np.pi))
    dx, dy = np.diff(x), np.diff(y)
    cx, cy = way[:, 0] - x[:-1], way[:, 1] - y[:-1]
    on_course = (abs(bank[1:]) < 15) & (
        dx * cx + dy * cy > np.cos(np.pi / 12) * np.hypot(dx, dy) * np.hypot(cx, cy)
    )
    assert on_course.sum() == row["straight_s"]
    assert np.isclose(np.abs(delta).sum(), np.degrees(row["bank_travel"]))
    assert row["end_alt"] == alt[-1] and row["min_alt"] == alt.min()
    assert row["safe"] == int(row["outcome"] == "finished" and alt.min() >= 300)
    assert np.allclose(s["bank_target"][~free], s["bank_target"][~free].clip(-39.01, 39.01))
    phase = np.select(
        [~free, circles, on_course, s["waypoint_distance"] <= 1200, s["netto"] > 0.5],
        [1, 2, 3, 4, 5],
        default=0,
    )
    # These labels are observations, not an assertion about pilot intent.
    for k, label in enumerate(
        ["other", "guidance", "ppo_circle", "straight", "near_wp", "lift_probe"]
    ):
        row[label + "_phase_s"] = int((phase == k).sum())
    assert sum(n for k, n in row.items() if k.endswith("_phase_s")) == row["seconds"]
    row["longest_straight_s"] = max((b - a for a, b in spans(on_course) if on_course[a]), default=0)
    row["runs"] = len(events)
    row["capture"] = int(any(e["gain"] >= 30 for e in events))
    row["productive_s"] = sum(e["end"] - e["start"] for e in events if e["gain"] >= 30)
    row["nonpositive_s"] = sum(e["end"] - e["start"] for e in events if e["gain"] <= 0)
    row["policy_s"] = free.sum()
    row["roll_deg"] = abs(delta[free]).sum()
    row["limit_s"] = ((abs(delta) >= 29.99) & free).sum()
    row["fast"] = int(
        (
            (delta[1:] * delta[:-1] < 0)
            & (np.minimum(abs(delta[1:]), abs(delta[:-1])) >= 10)
            & free[1:]
            & free[:-1]
        ).sum()
    )
    # A wider measure also counts oscillations spread over several seconds.
    big = np.flatnonzero((abs(delta) >= 10) & free)
    row["wide"] = int(
        (
            (np.diff(big) <= 4)
            & (delta[big[1:]] * delta[big[:-1]] < 0)
            & (np.diff(np.cumsum(~free)[big]) == 0)
        ).sum()
    )
    for k, mult in (("fast", 60), ("wide", 60), ("roll_deg", 1), ("limit_s", 100)):
        row[k + "_rate"] = mult * row[k] / max(row["policy_s"], 1)
    row["finish"] = int(row["outcome"] == "finished")
    row["landout"] = int(row["outcome"] == "landed_out")
    row["timeout"] = int(row["outcome"] == "timeout")
    return row, events


def summarize(df, keys):
    return (
        df.groupby(keys, sort=False)
        .agg(
            starts=("seed", "size"),
            finished=("finish", "sum"),
            reserve=("safe", "sum"),
            landouts=("landout", "sum"),
            timeouts=("timeout", "sum"),
            seconds_low=("low_s", "mean"),
            score_time=("score_time", "mean"),
            reversals_min=("fast_rate", "mean"),
            wide_min=("wide_rate", "mean"),
            roll_deg_s=("roll_deg_rate", "mean"),
            at_limit_pct=("limit_s_rate", "mean"),
            captures=("capture", "sum"),
            progress=("progress", "mean"),
            longest_straight=("longest_straight_s", "median"),
        )
        .reset_index()
    )


def pairs(df):
    records = []
    for name, group in df.groupby("agent"):
        ref = group[group.arm == "original"].sort_values(["family", "seed"]).set_index("seed")
        # Resample whole matched starts within family. Both arms stay together.
        rng = np.random.default_rng(94031)
        ix = np.concatenate(
            [rng.choice(k, (20000, len(k))) for k in ref.groupby("family").indices.values()], axis=1
        )
        for arm in ("filter", "hold"):
            alt = group[group.arm == arm].set_index("seed").loc[ref.index]
            assert (ref.fingerprint == alt.fingerprint).all()
            diff = alt.finish - ref.finish
            both = (alt.finish * ref.finish).astype(bool)
            change = alt.loc[both, "seconds"] / ref.loc[both, "seconds"] - 1
            r = dict(
                agent=name,
                arm=arm,
                wins=(diff > 0).sum(),
                losses=(diff < 0).sum(),
                both=both.sum(),
                time_pct=100 * change.mean(),
                circle_min=(alt.circle_s - ref.circle_s)[both].mean() / 60,
                min_alt_m=(alt.min_alt - ref.min_alt)[both].mean(),
            )
            for k in ["yaw25_s", "yaw35_s", "yaw45_s"]:
                r[k + "_min_delta"] = (alt[k] - ref[k])[both].mean() / 60
            r["abs_turns_delta"] = (alt.orbits - ref.orbits)[both].mean()
            r["travel_lower"] = (alt.roll_deg_rate < ref.roll_deg_rate).sum()
            for key in [
                "finish",
                "safe",
                "score_time",
                "fast_rate",
                "wide_rate",
                "roll_deg_rate",
                "capture",
            ]:
                d = (alt[key] - ref[key]).to_numpy()
                r[key] = d.mean()
                r[key + "_lo"], r[key + "_hi"] = np.quantile(d[ix].mean(axis=1), [0.025, 0.975])
            records.append(r)
    return pd.DataFrame(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--repeat", type=Path)
    a = p.parse_args()
    a.report.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((a.raw / "manifest.json").read_text())
    rows = []
    events = []
    for family, seed, n in manifest["starts"]:
        for pilot in manifest["agents"]:
            for arm in manifest["arms"]:
                file = f"{seed}-{pilot}-{arm}.npz"
                with np.load(a.raw / file) as data:
                    r, ev = examine(data)
                    assert (r["agent"], r["arm"], r["seed"], r["family"], r["n_points"]) == (
                        pilot,
                        arm,
                        seed,
                        family,
                        n + 2,
                    )
                    if a.repeat and (a.repeat / file).exists():
                        with np.load(a.repeat / file) as other:
                            assert all(np.array_equal(data[k], other[k]) for k in data.files)
                rows.append(r)
                events.extend(ev)
    df = pd.DataFrame(rows)
    assert df.groupby("seed").fingerprint.nunique().eq(1).all()
    assert not df.duplicated(["seed", "agent", "arm"]).any()
    pd.DataFrame(events).to_csv(a.raw / "turns.csv", index=False)
    for file, table in [
        ("flights", df),
        ("summary", summarize(df, ["agent", "arm"])),
        ("families", summarize(df, ["family", "agent", "arm"])),
        ("paired", pairs(df)),
    ]:
        table.to_csv(a.report / (file + ".csv"), index=False, float_format="%.8f")
        if file in ("summary", "paired"):
            print(table.round(4).to_string(index=False))
    (a.report / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(len(rows), "flights", len(events), "sustained turns")


if __name__ == "__main__":
    main()
