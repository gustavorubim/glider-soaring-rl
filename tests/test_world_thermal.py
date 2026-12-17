"""Thermal intelligence invariants, using synthetic inputs only."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "tests")]

import world_thermal_collect as collect  # noqa: E402
import world_thermal_geometry as geom  # noqa: E402
import world_thermal_report as scoring  # noqa: E402
import world_thermal_route as route  # noqa: E402
from test_world import lone  # noqa: E402
from world_pilot import packaged  # noqa: E402
from world_thermal_student import expand  # noqa: E402

from soaring_rl.world import cockpit  # noqa: E402
from soaring_rl.world import flight as f  # noqa: E402


def test_different_climb_alternatives():
    for t in range(7):
        k = np.full(6, f.RIGHT)
        a = np.ones((6, 5)) * 0.9
        collect.intervene(t, np.arange(6), k.copy(), k, a)
        assert k[0] == f.RIGHT
        assert (k[1] == f.CRUISE) == (t == 0)
        assert (k[2] == f.CRUISE) == (t == 3)
        assert (k[3] == f.CRUISE) == (t == 6)
        assert (a[4, 3] == 0) == (t < 3)
        assert a[5, 2] <= 0.95


def test_geometry_uses_instruments():
    s, p, _ = lone()
    std = np.ones((1, 9, 4))
    bank = np.array([0.65])
    assert tuple(collect.RADII) == geom.RADII
    b, d = geom.choices(s[None], p[None], bank, std)
    assert 0.4 <= b[0] <= 0.95
    assert not d.any()
    std[:, 1, :] = 4
    noisy = s.copy()
    noisy[: f.INSTRUMENT] = 999
    a, x = geom.choices(noisy[None], p[None], bank, std)
    assert b[0] == a[0]
    np.testing.assert_array_equal(x, [[-55, 0]])


def test_camera_scene_and_mask():
    s, p, sky = lone()
    s[f.S_CBASE] = 0
    w = np.zeros((1, 2, 10, 13, 24, 24), np.float32)
    blank = route.expose(
        np.array([0]), s[None], p[None], sky[None], w, np.array([445], np.uint64), 5000.0
    )
    assert not blank.any()
    o = np.ones((1, cockpit.WIDTH))
    r = np.zeros(1)

    def act(frame, state):
        return route.visual(frame, o, state[None], r, r, np.array([10]))

    assert not act(blank, s).any()
    blank[0, 0] = [0.3, 0.4, 0.19, 0.2]
    assert act(blank, s)[0] > 0
    changed = s.copy()
    changed[: f.INSTRUMENT] = 999
    np.testing.assert_array_equal(act(blank, changed), act(blank, s))


def test_student_inputs():
    obs = torch.zeros(2, cockpit.WIDTH)
    obs[1, 26], obs[1, 29] = 1, 0.4
    zeros = expand(obs, None)
    assert not zeros[:, -6:].any()
    net = torch.nn.Linear(cockpit.WIDTH, 6)
    net.bias.data.fill_(1)
    z = expand(obs, (net, torch.zeros(cockpit.WIDTH), torch.ones(cockpit.WIDTH)))
    assert z.shape == zeros.shape and z[0, -1] == 0 and z[1, -1] != 0
    torch.testing.assert_close(z[:, :-6], obs)


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_search(mode):
    s, p, sky = lone()
    s[f.S_TOP], s[f.S_WST] = 1500, 1.8
    sky[0:4] = [1253, 1200, 1400, 0.55]
    w = np.ones((1, 2, 10, 13, 24, 24), np.float32)
    p[f.P_DAY] = 0
    args = (
        np.array([0]),
        s[None],
        p[None],
        sky[None],
        w,
        np.zeros((1, 2, 2, 2, 2), np.int16),
        np.ones((1, 5)),
        np.array([0.2]),
        np.array([0.15]),
        mode,
    )
    shift = route.search(*args)
    assert np.isfinite(shift).all() and abs(shift[0]) <= 0.3121
    if mode == 0:
        w[:, 1] = 300
        sky[:] = 0
        np.testing.assert_array_equal(shift, route.search(*args))


def test_fixed_promotion_gate():
    row = dict(speed=[1.2, 0.3, 2], finish=[0], reserve=[0], no_field=[0], speed_by_seed=[1] * 5)
    bound = dict(
        score=[0, -0.1, 0.1],
        panels={k: dict(row) for k in (*scoring.MAIN, *scoring.EXTRA)},
        by_seed=[0] * 5,
        failures=[],
    )
    assert not scoring.gate(bound, bound)
    bound["panels"]["stress"]["finish"] = [-1.01]
    assert scoring.gate(bound, bound)
    bound["panels"]["normal"]["no_field"] = [0.26]
    assert scoring.failures(bound)


def test_finalist_and_receipts():
    folder = ROOT / "docs/world/thermal"
    lock = json.loads((folder / "freeze.json").read_text())
    val = json.loads((folder / "val.json").read_text())
    result = json.loads((folder / "thermal.json").read_text())
    winner = scoring.winner(val["changes"])
    assert winner == lock["finalist"] == result["finalist"]
    assert winner not in scoring.REFERENCES

    def expected(split, panels, arms):
        return {
            f"{split}/{panel}--{arm}-{seed}.csv"
            for panel in panels
            for arm in arms
            for seed in (4, 1, 2, 3, 5)
        }

    primary = ("normal", "rough16")
    sensitivity = ("stress", "les")
    finalists = ("core", winner)
    eligible = ("core", "extra", *scoring.CANDIDATES)
    assert set(val["receipts"]) == expected("val", primary, eligible) | expected(
        "val", ("normal",), scoring.REFERENCES
    )
    assert set(lock["raw"]) == expected("val", sensitivity, finalists)
    assert set(result["receipts"]) == expected("thermal", primary + sensitivity, finalists)
    reasons = scoring.gate(val["changes"][winner], result["against_core"], result["against_extra"])
    assert reasons == result["failures"]
    assert result["promote"] == (not reasons)
    for filename, sha in lock["files"].items():
        if filename.startswith("models/") or filename.startswith("docs/"):
            assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == sha


def test_standalone_replays():
    folder = ROOT / "docs/world/thermal/demo"
    manifest = json.loads((folder / "cases.json").read_text())
    start, end = manifest["pool"]
    for case in ("gain", "loss"):
        pair = manifest[case]
        ids = {row["result"]["seed"] for row in pair.values()}
        assert len(ids) == 1 and start <= ids.pop() < end
        for arm, row in pair.items():
            raw = (folder / f"{case}-{arm}.csv").read_bytes()
            assert hashlib.sha256(raw).hexdigest() == row["scored"]
            assert (row["result"]["outcome"] == f.FINISHED) == ((arm == "core") == (case == "loss"))


def test_cadence_and_sensor_fallback():
    assert route.CAMERA == {"camera": (5000, 2), "short": (2500, 2), "slow": (5000, 6)}
    w = np.zeros((1, 2, 10, 13, 24, 24), np.float32)
    s, p, sky = lone()
    s[f.S_CBASE] = 1500
    sky[route.air.KIND] = 1
    frame = route.expose(
        np.array([0]), s[None], p[None], sky[None], w, np.array([151], np.uint64), 5000.0
    )
    assert not frame.any()


def test_camera_packaging(monkeypatch):
    from test_world import weather

    from soaring_rl.world import fleet

    monkeypatch.setattr(fleet, "prepare", weather)
    monkeypatch.setattr(fleet.Book, "_cache", fleet.Book())
    monkeypatch.setattr(fleet, "_STARTS", {})
    pilot, kw = packaged("camera", "cpu")
    assert isinstance(pilot, route.Route)
    assert pilot.arm == "camera"
    rows = route.W.fly(pilot, range(4), **kw)
    assert len(rows) == 4 and rows.km.notna().all()
    assert not pilot.frame.any() and not pilot.pending.any()
