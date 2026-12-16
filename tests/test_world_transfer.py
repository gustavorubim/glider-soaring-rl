"""Check pairing, evaluation, and publication without model weights or a GPU."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from world_holdout import calendar
from world_media import S, advance_camera, verify_replay
from world_robustness import COUNT, FIRST, LOCK, read_rows
from world_transfer import ROOT, digest, recipe
from world_transfer_report import compare, matched, select

from soaring_rl.world.policy import load


def test_recommended_checkpoint_matches_locked_study():
    lock = json.loads(LOCK.read_text())
    val = json.loads(LOCK.with_name("val.json").read_text())
    confirm = json.loads(LOCK.with_name("confirm.json").read_text())
    assert select(val["differences"]) == (lock["winner"], lock["sensor"])
    assert confirm["promote"] and confirm["stress_wins"] >= 4
    assert confirm["differences"][lock["winner"]]["stress"]["finish"][1] > 0
    path = ROOT / "models/world/wide.pt"
    assert digest(path) == lock["finalists"][lock["winner"] + "-4"]
    assert digest(ROOT / "models/world/pilot.pt") == lock["finalists"]["base-4"]
    actor, run = load(path)
    assert actor.config["width"] == 215 and run["map"] == "learned"
    assert run["seconds"] == lock["seconds"] and run["every"] == lock["every"]
    assert not run["teacher"] and run["at"] == 2_097_152


def test_published_flights_use_disjoint_scored_seeds():
    folder = LOCK.parent / "demo"
    cases = json.loads((folder / "cases.json").read_text())
    for name, case in cases.items():
        path = (folder / name).with_suffix(".csv")
        assert digest(path) == case["scored_sha256"]
        assert digest(ROOT / "models/world" / case["pilot"]) == case["weights"]
        assert case["seed"] == pd.read_csv(path).seed.item()
        assert all(not start <= case["seed"] < start + COUNT for start in FIRST.values())

def test_calendar_is_distinct_from_training_and_original_test():
    jobs = list(calendar())
    assert len(jobs) == len({d for _, d, _ in jobs}) == 64
    assert all(d.startswith("2022") and s == "confirm" for _, d, s in jobs)


def test_camera_keeps_past_scans_across_time_jumps():
    s = [0.0] * len(S)
    s[S["t"]] = 1850
    advance_camera(s, 1850, (2, -1))
    assert s[S["scan_0_x"]] == 3600
    assert s[S["scan_1_y"]] == -300
    s[S["t"]] += 300
    advance_camera(s, 300, (1, 2))
    assert s[S["scan_0_x"]] == 3600
    assert s[S["scan_1_y"]] == -1350


def test_factorial_training_pairs_are_comparable():
    files = {"world-4": "parent", "upper": "teacher"}
    ref = recipe("control", 4, files)
    for name in ("wide", "guided", "both"):
        a = recipe(name, 4, files)
        assert a.seed == ref.seed and a.start == ref.start and a.decisions == ref.decisions
        assert a.fixed_budget and a.map == "learned"
        assert bool(a.mix) == (name in ("both", "wide"))
        assert bool(a.teacher) == (name in ("both", "guided"))


def sample():
    return pd.DataFrame(
        dict(
            seed=[1, 2],
            region="florida",
            day=20220710,
            hour=2,
            condition="blue",
            glider="LS4",
            km=50,
            les=False,
            elev=17,
            outcome=1,
            limit=5000,
            seconds=2400,
            circle_s=800,
            low_s=0,
            cruise_s=1600,
            circles=3,
            done_km=50,
            overrides=0,
            finish=True,
            reserve=True,
            field=False,
            no_field=False,
            timeout=False,
            override=False,
            low=500,
            speed=75,
            circle=800 / 60,
        )
    )


def test_only_shared_finishes_enter_paired_speed():
    a, b = sample(), sample()
    a.loc[1, ["outcome", "finish", "reserve", "field"]] = [2, False, False, True]
    a["speed"] = [81, 600]
    d = compare([(a, b)], draws=32)
    assert d["speed"] == [6, 6, 6]
    assert d["finish"] == [-50, -50, -50]
    b.loc[0, "km"] = 45
    with pytest.raises(ValueError, match="Scenario mismatch"):
        matched(a, b)


def test_validation_prefers_robust_gain_within_tolerances():
    def row(gain, loss, risk):
        neutral = dict(finish=[0], reserve=[loss], speed=[0], no_field=[0])
        return dict(normal=neutral, stress=dict(neutral, finish=[gain], no_field=[risk]))

    selection = select(
        dict(
            control=row(0, 0, 0),
            wide=row(3, -1, 0),
            guided=row(5, -2, 0),
            both=row(3, -1, 1),
            ground=row(0, 0, -3),
            margin=row(0, 0, -2),
        )
    )
    assert selection == ("wide", "ground")


def test_replay_requires_matching_scored_row(tmp_path):
    path = tmp_path / "flight.csv"
    d = sample()
    d.to_csv(path, index=False)
    r = d.iloc[0].to_dict()
    assert len(verify_replay(path, r)) == 64
    with pytest.raises(ValueError, match="seconds"):
        verify_replay(path, dict(r, seconds=r["seconds"] + 1))
    pd.concat((d, d)).to_csv(path, index=False)
    with pytest.raises(ValueError, match="one scored row"):
        verify_replay(path, r)


def test_panel_refuses_duplicate_and_wrong_split_seeds(tmp_path):
    path = tmp_path / "scores.csv"
    start = FIRST["val"]
    data = pd.DataFrame(dict(seed=range(start, start + COUNT), outcome=1))
    data.to_csv(path, index=False)
    assert len(read_rows(path, "val")) == COUNT
    with pytest.raises(ValueError, match="Incomplete"):
        read_rows(path, "confirm")
    data.loc[1, "seed"] = start
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicated"):
        read_rows(path, "val")
