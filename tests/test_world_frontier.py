"""Test lab protocol, hypothetical approaches and pilot-facing probability estimates."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from world_frontier_flights import LOCK, approach, expected
from world_frontier_map import Probability
from world_frontier_report import choose, promote
from world_frontier_train import ARMS, IDX, thermal_cost
from world_frontier_weather import calendar
from world_media import verify_replay
from world_pilot import packaged
from world_transfer import SEEDS, digest

from soaring_rl.world import cockpit, fleet
from soaring_rl.world import flight as f


def test_preregistered_weather_and_flight_counts():
    dates = list(calendar())
    assert len(set(q[1] for q in dates)) == len(dates) == 96
    assert all(q[1].startswith("2021") and q[2] == "frontier" for q in dates)
    assert len(set(expected("val"))) == 105
    assert len(set(expected("frontier", "both"))) == 40
    assert len(set(expected("frontier", "extra"))) == 30
    assert len(SEEDS) == 5


def test_selection_and_demo_receipts():
    lock = json.loads(LOCK.read_text())
    val = LOCK.parent / "val.json"
    assert digest(val) == lock["val"]
    winner = choose(json.loads(val.read_text())["differences"])
    assert winner == lock["winner"]
    demo = LOCK.parent / "demo"
    cases = json.loads((demo / "cases.json").read_text())
    for kind in ("gain", "loss"):
        for arm in ("wide", winner):
            item = cases[kind][arm]
            result = item["result"]
            assert item["weights"] == lock["finalists"][arm + "-4"]
            assert cases["seed_start"] <= result["seed"] < cases["seed_start"] + cases["pool_size"]
            assert item["scored"] == verify_replay(demo / f"{kind}-{arm}.csv", result)
            assert (result["outcome"] == f.FINISHED) == ((arm == winner) == (kind == "gain"))


def test_no_map_pilot_matches_promotion_and_is_invariant_to_map_values():
    lock = json.loads(LOCK.read_text())
    report = json.loads((LOCK.parent / "frontier.json").read_text())
    assert report["promote"] and lock["winner"] == report["winner"] == "blind"
    assert promote(lock["eligible"], report["differences"]["blind"], report["stress_wins"])
    # The published file differs from the locked one only in a training note: see published.json.
    path, note = fleet.ROOT / "models/world/no-map.pt", json.loads((LOCK.parent / "published.json").read_text())
    assert note["original"] == lock["finalists"]["blind-4"] and note["published"] == digest(path)
    saved, h = torch.load(path, map_location="cpu", weights_only=True), hashlib.sha256()
    for k, v in sorted(saved["weights"].items()):
        h.update(f"{k}{tuple(v.shape)}{v.dtype}".encode() + v.numpy().tobytes())
    assert h.hexdigest() == note["weights"] and saved["run"]["start"] == "models/world/wide.pt"
    pilot, settings = packaged("no-map")
    assert settings == dict(seconds=10, every=24, estimator=None)
    x = torch.zeros(8, cockpit.WIDTH)
    y = x.clone()
    y[:, cockpit.SLICES["map"]] = 10
    with torch.no_grad():
        for a, b in zip(pilot.pilot.heads(x)[:2], pilot.pilot.heads(y)[:2], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_decision_cost_uses_elapsed_circle_time_and_reserve():
    obs = np.zeros((7, cockpit.WIDTH))
    obs[:, IDX["is_left"]] = 1
    obs[:, IDX["mode_time"]] = 0.25
    obs[:, IDX["agl"]] = [0.9, 0.9, 0.5, 0.5, 0.5, 0.9, 0.5]
    obs[:, IDX["te30"]] = [0, 0, 0.3, 0.3, 0.3, 0, 0.3]
    obs[:, IDX["margin0"]] = -1
    obs[4, IDX["margin0"]] = 0.3
    obs[5, IDX["mode_time"]] = 0.1
    obs[6, IDX["is_left"]] = 0
    actions = np.array([f.LEFT, f.CRUISE, f.CRUISE, f.RIGHT, f.CRUISE, f.LEFT, f.CRUISE])
    np.testing.assert_allclose(thermal_cost(obs, actions), [-0.025, 0, -0.12, 0, 0, 0, 0])


def test_probability_map_never_reads_truth():
    class Tap:
        maps = np.zeros((3, 13, 24, 24), np.float32)

        @property
        def truth(self):
            raise AssertionError("Hidden labels must be inaccessible")

    model = torch.nn.Conv2d(13, 4, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    result = Probability(model, device="cpu")(Tap(), np.array([2, 0]))
    assert result.shape == (2, 2, 24, 24)
    np.testing.assert_allclose(result[:, 0], 0.925)
    np.testing.assert_allclose(result[:, 1], 0)


def test_select_and_promote_conservatively():
    def row(gain, miss=0):
        plain = dict(finish=[0], reserve=[0], speed=[0], no_field=[0])
        return dict(
            normal=plain, stress=dict(plain, finish=[gain, gain - 0.5, gain + 1], no_field=[miss])
        )

    trials = dict.fromkeys(ARMS, row(0.1))
    trials.update(prob=row(0.8), blind=row(2, 1))
    assert choose(trials) == "prob"
    assert promote(True, trials["prob"], 4)
    assert not promote(True, trials["prob"], 3)
    assert not promote(True, trials["extra"], 5)
    assert not promote(False, trials["prob"], 5)
    assert not promote(True, trials["blind"], 5)


def test_counterfactual_approach_copies_aircraft_and_memory(monkeypatch):
    from tests.test_world import weather

    monkeypatch.setattr(fleet, "prepare", weather)
    monkeypatch.setattr(fleet.Book, "_cache", fleet.Book())
    monkeypatch.setattr(fleet, "_STARTS", {})
    b = fleet.Fleet(1, seed=90, reward=dict(fleet.REWARD))
    s = b.st[0]
    x, y = s[f.S_X], s[f.S_Y]
    before = [v.copy() for v in (s, b.rng, b.climbs)]
    args = (s, b.pr[0], b.sky[0], b.vol, b.meta, b.climbs[0], b.book.W, b.rng[0])
    assert approach(*args, x, y) == 1
    assert approach(*args, x + 30000, y) == 0
    for a, z in zip(before, (s, b.rng, b.climbs), strict=True):
        np.testing.assert_array_equal(a, z)
    s[f.S_H] = s[f.S_GND] + 45.0
    assert approach(*args, x, y) == 0
