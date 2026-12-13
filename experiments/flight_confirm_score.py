"""Confirm the frozen combination, reproduce interventions, and draw a shared route."""

import json

import numpy as np
import pandas as pd
from flight_assist import Assist, verify
from flight_confirm import ARMS, OUT, REPORT, digest, study
from flight_scores import save
from flight_visuals import median_start, movie
from phase_analysis import compare
from phase_bank import BankResponse
from roll_analysis import examine, summarize
from roll_replays import load, scene

ROOT = OUT / "confirm"


def replay_control(z):
    assist = Assist()
    response = BankResponse()
    s = dict(zip(z["fields"], z["trace"].T, strict=True))
    x, y, _, bank, speed, h = z["initial"]
    tags = []
    for i, request in enumerate(s["requested_bank"]):
        guided = bool(s["guided"][i])
        action = assist.act(
            np.array([request / 60, (s["requested_speed"][i] - 24) / 10]),
            guided,
            x,
            y,
            h,
            s["netto"][i],
            s["wx"][i],
            s["wy"][i],
            s["indicated_alt"][i],
            speed,
            s["waypoint_distance"][i],
        )
        if guided or assist.elapsed:
            response.reset()
            tags.append("Guidance" if guided else "Tracker")
            assert not (guided and assist.elapsed)
            if not guided:
                assert abs(action[0] * 60 - s["bank_target"][i]) < 1e-5
        else:
            target = response.target(
                request,
                bank,
                s["netto"][i],
                s["indicated_climb"][i],
                s["waypoint_distance"][i],
                s["waypoint"][i],
            )
            assert abs(target - s["bank_target"][i]) < 1e-5
            tags.append(response.mode.title())
        if not guided:
            assert abs(24 + action[1] * 10 - s["speed_target"][i]) < 1e-5
        x, y, h, speed, bank = (s[k][i] for k in ("x", "y", "heading", "speed", "bank"))
    return np.array(tags)


def score():
    frozen = (REPORT / "confirmation.json").read_text()
    assert (ROOT / "manifest.json").read_text() == frozen
    m = json.loads(frozen)
    for file, h in m["hashes"].items():
        assert digest(study.ROOT / file) == h
    data = []
    for panel, plan in m["panels"].items():
        for family, seed, n in plan["starts"]:
            for arm in ARMS:
                path = ROOT / f"{seed}-completion-{arm}.npz"
                with np.load(path) as z:
                    row, _ = examine(z)
                    if arm == "hybrid":
                        active = replay_control(z) == "Tracker"
                    elif arm == "tracker":
                        active = verify(path)
                    else:
                        active = np.zeros(1, bool)
                assert (row["family"], row["seed"], row["n_points"], row["arm"]) == (
                    family,
                    seed,
                    n + 2,
                    arm,
                )
                row["speed_kmh"] = row["km"] * 3600 / row["seconds"] if row["finish"] else np.nan
                data.append(dict(panel=panel, active_s=active.sum(), **row))
    df = pd.DataFrame(data)
    assert len(df) == 360 and df.groupby("seed").fingerprint.nunique().eq(1).all()
    assert not set(df.seed) & set(pd.read_csv(REPORT / "assist-flights.csv").seed)
    (REPORT / "confirm").mkdir(exist_ok=True)
    save("confirm/flights", df)
    pairs = []
    for panel, block in [("all", df), *df.groupby("panel")]:
        for arm, ref in [("tracker", "original"), ("hybrid", "original"), ("hybrid", "tracker")]:
            pairs.append(
                compare(
                    block[block.arm == arm], block[block.arm == ref], panel, "completion", arm, ref
                )
            )
    save("confirmation-effects", pd.DataFrame(pairs))
    save("confirmation-families", summarize(df, ["panel", "family", "arm"]))
    results = summarize(pd.concat([df, df.assign(panel="all")]), ["panel", "arm"])
    save("confirmation-summary", results)
    print(results.round(3).to_string(index=False), flush=True)
    return df


def render(df):
    o, t, h = [df[df.arm == a].set_index("seed") for a in ARMS]
    shared = (
        (o.finish * t.finish * h.finish == 1)
        & (o.n_points >= 4)
        & (o.family != "easy")
        & (h.active_s > 0)
    )
    if not shared.any():
        shared = o.finish * t.finish * h.finish == 1
    cases = {}
    for label, values in [
        ("combined", o.seconds[shared]),
        ("combined-gain", h.seconds[(h.finish == 1) & (o.finish == 0)]),
        ("combined-loss", o.seconds[(h.finish == 0) & (o.finish == 1)]),
    ]:
        if values.empty:
            continue
        seed = median_start(values)
        tracks = [load(seed, "completion", a, ROOT, REPORT / "confirm") for a in ARMS]
        for track in tracks:
            r = track["row"]
            r.update(finish=r["outcome"] == "finished", landout=r["outcome"] == "landed_out")
        tracks[1]["modes"] = np.where(
            verify(ROOT / f"{seed}-completion-tracker.npz"),
            "Tracker",
            np.where(tracks[1]["s"]["guided"], "Guidance", "Policy"),
        )
        with np.load(ROOT / f"{seed}-completion-hybrid.npz") as z:
            tracks[2]["modes"] = replay_control(z)
        draw, length = scene(tracks, labels=["Original", "Lift tracker", "Tracker + adaptive"])
        cases[label] = dict(seed=seed, seconds=length, panel=o.loc[seed, "panel"], arms=ARMS)
        if label == "combined":
            movie(label, draw, length, 360)
        else:
            draw(length).save(REPORT / f"{label}.png")
    (REPORT / "confirmation-cases.json").write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    render(score())
