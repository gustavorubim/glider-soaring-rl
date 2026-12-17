"""Causality, hidden-state independence and selection checks for the optical pilots."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "tests")]

import world_sense as W  # noqa: E402
import world_visual_predict as predict  # noqa: E402
import world_visual_report as report  # noqa: E402
import world_visual_sensor as sensor  # noqa: E402
from test_world import STILL, lone, weather  # noqa: E402
from world_visual_fit import labels  # noqa: E402
from world_visual_weather import DOCS, calendar  # noqa: E402

from soaring_rl.world import cockpit, fleet  # noqa: E402
from soaring_rl.world import flight as f  # noqa: E402


def test_delayed_frame_motion_dropped_detection_and_row_reuse(monkeypatch):
    calls = []

    def expose(ids, *args):
        calls.append(ids.tolist())
        raw = np.zeros((len(ids), sensor.BINS, 4))
        if len(calls) == 1:
            raw[:, 0] = [0, np.pi / 4, 0.12, 0.5]
        return raw

    monkeypatch.setattr(sensor, "expose", expose)
    st = np.zeros((2, f.NS))
    st[:, f.S_WN] = 3
    a = SimpleNamespace(
        st=st,
        pr=None,
        sky=None,
        names=[dict(seed=10), dict(seed=20)],
        book=SimpleNamespace(W=None),
        course=lambda: np.array([[0.0, 1.0], [0.0, 1.0]]),
    )
    cam = sensor.Camera(2)
    o = np.zeros((2, cockpit.WIDTH))
    o[:, 9], o[:, 12], o[:, sensor.TOP] = 1, 0.8, 0.9
    assert not cam.read(a, o).any()
    st[:, f.S_GY] = 300
    o[:, sensor.TOP] = 0.4
    got = cam.read(a, o)
    assert got[0, 0, 0] == pytest.approx(730)
    assert got[0, 0, 5] == pytest.approx(0.5)
    assert sensor.optical(got)[0, 12] > 0
    cam.reset(np.array([True, False]))
    assert not cam.frame[0].any() and not cam.pending[0].any()
    got = cam.read(a, o)
    assert got[1, 0, 0] == pytest.approx(760)
    assert not got[0].any()
    assert not cam.read(a, o).any()
    assert calls == [[0, 1], [0, 1]]


def test_only_measured_data_after_exposure():
    s, _, _ = lone()
    frame = np.zeros((1, sensor.BINS, 4))
    frame[0, 0] = [0.3, 0.3, 0.07, 0.8]
    pose = np.array([[0.0, 0.0, 800.0]])
    track = np.array([[0.0, 1.0]])
    obs = np.ones((1, cockpit.WIDTH), np.float32)

    def inputs(st):
        clouds = sensor.relative(frame, pose, np.array([10]), st, track)
        x = predict.features(np.array([0]), obs, st, clouds)
        return sensor.extend(obs, clouds), x

    direct, x = inputs(s[None])
    assert x.shape == (1, 7, 8, predict.WIDTH)
    assert x[..., 14].max() > 0
    assert direct[0, -1] > 0
    s[: f.INSTRUMENT] = np.nan
    raw, y = inputs(s[None])
    np.testing.assert_array_equal(raw, direct)
    np.testing.assert_array_equal(x, y)
    assert np.isfinite(y).all()


def test_blank_sensor_and_zero_initialized_actor_preserve_policy():
    base = W.load(ROOT / "models/world/core.pt", "cpu")[0].base
    wider = W.widen(base, sensor.WIDTH)
    obs = np.ones((5, cockpit.WIDTH), np.float32)
    blank = np.zeros((5, sensor.BINS, 6), np.float32)
    np.testing.assert_array_equal(sensor.extend(obs, blank), sensor.extend(obs, None))
    before = base.heads(torch.tensor(obs))
    expanded = sensor.extend(obs, blank)
    expanded[:, -sensor.WIDTH :] = 1
    after = wider.heads(torch.tensor(expanded))
    for a, b in zip(before[:2], after[:2], strict=True):
        torch.testing.assert_close(a, b)
    actions = np.full((5, 5), 0.2)
    predict.steer(None, np.zeros(5), actions, blank, obs, np.zeros((5, f.NS)))
    np.testing.assert_array_equal(actions, 0.2)


def test_prediction_targets_do_not_move_the_aircraft():
    s, p, sk = lone()
    old = s.copy()
    grid, _ = weather()
    x = np.ones((1, 7, 8, predict.WIDTH), np.float32)
    y = labels(np.array([0]), s[None], p[None], sk[None], grid, *STILL, np.array([[0.0, 1.0]]), x)
    assert y.shape == (1, 7, 8) and np.isfinite(y).all()
    np.testing.assert_array_equal(s, old)


def test_cpu_pilot_smoke(monkeypatch):
    monkeypatch.setattr(fleet, "prepare", weather)
    monkeypatch.setattr(fleet.Book, "_cache", fleet.Book())
    monkeypatch.setattr(fleet, "_STARTS", {})
    for arm in ("direct", "control", "predict"):
        base = W.load(ROOT / "models/world/core.pt", "cpu")[0]
        if arm != "predict":
            base = W.Thinker(W.widen(base.base, sensor.WIDTH))
        actor = sensor.Visual(base, arm, predict.network(), "cpu")
        a = W.Air(4, split="val", reward=dict(fleet.REWARD))
        for _ in range(3):
            k, act = actor(a.observe(), a)
            assert k.shape == (4,) and np.isfinite(act).all()
            _, ended = a.step(k, act)
            actor.reset(ended)
            a.finish()


def test_same_metric_against_all_baselines():
    def result(score, speed):
        return dict(
            score=[score, score - 0.1],
            by_seed=[score] * 5,
            failures=[],
            rank=score,
            panels=dict(
                normal=dict(speed=[speed, speed - 0.1], speed_by_seed=[speed] * 5),
                stress=dict(finish=[0]),
                les=dict(finish=[0]),
            ),
        )

    val = dict(core=result(1, 0), camera=result(1, 0))
    assert not report.decision(val, val)
    assert report.decision(val, dict(core=result(1, 0), camera=result(0, 1.5)))
    val["camera"]["by_seed"] = [1, 1, 1, -1, -1]
    assert report.decision(val, val)
    val["camera"]["failures"] = ["reserve"]
    assert report.winner(dict(predict=val, direct=dict(core=result(0, 0)))) == "direct"


def test_separate_calendar_when_archives_available():
    archive = json.loads((DOCS / "weather.json").read_text())
    scheduled = archive["loaded"] + archive["missing"]
    assert len(scheduled) == len({d for _, d, _ in scheduled}) == 96
    assert all(day.startswith("2020") and split == "visual" for _, day, split in scheduled)
    earlier = ("hrrr", "world-2022", "frontier-2021", "sensing-2022", "thermal-2021")
    if not all((fleet.ROOT / f"data/world/{name}.npz").exists() for name in earlier):
        pytest.skip("local archive needed")
    assert set(map(tuple, scheduled)) == set(calendar())


def test_validation_and_confirmation_records():
    val = json.loads((DOCS / "val.json").read_text())
    lock = json.loads((DOCS / "freeze.json").read_text())
    final = json.loads((DOCS / "visual.json").read_text())
    winner = report.winner(val["changes"])
    assert winner == lock["finalist"] == final["finalist"]
    assert set(lock["seeds"]) == {1, 2, 3, 4, 5}
    assert lock["first"] == 973000000
    assert set(final["changes"]) == (
        {"core", "camera", "control"} if winner == "direct" else {"core", "camera"}
    )
    failures = report.decision(val["changes"][winner], final["changes"])
    assert failures == final["failures"]
    assert (not failures) == final["promote"]

    def expected(split, arms, panels):
        return {
            f"{split}/{panel}--{arm}-{seed}.csv"
            for arm in arms
            for panel in panels
            for seed in lock["seeds"]
        }

    main = ("normal", "rough16")
    assert set(val["receipts"]) == expected("val", report.ARMS, main)
    assert set(final["receipts"]) == expected(
        "visual", {*final["changes"], winner}, main
    ) | expected("visual", ("core", winner), ("stress", "les"))
    for filename, sha in lock["files"].items():
        if filename.startswith(("docs/", "models/")):
            assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == sha


def test_scored_comparison_examples():
    demo = DOCS / "demo"
    cases = json.loads((demo / "cases.json").read_text())
    start, end = cases["pool"]
    assert (start, end) == (972000000, 972000256)
    for key, wins in (("gain", True), ("loss", False)):
        rows = cases[key]
        assert set(rows) == {"core", "predict", "direct"}
        ids = {v["result"]["seed"] for v in rows.values()}
        assert len(ids) == 1 and start <= ids.pop() < end
        assert (rows[cases["arm"]]["result"]["outcome"] == f.FINISHED) == wins
        assert (rows["core"]["result"]["outcome"] == f.FINISHED) != wins
        for arm, row in rows.items():
            raw = (demo / f"{key}-{arm}.csv").read_bytes()
            assert hashlib.sha256(raw).hexdigest() == row["scored"]


def test_packaged_predictor_matches_selected_weights(monkeypatch):
    from world_pilot import packaged

    lock = json.loads((DOCS / "freeze.json").read_text())
    expected = lock["files"]["experiments/results/world/visual/predict-4.pt"]
    assert (
        hashlib.sha256((ROOT / "models/world/visual-predictor.pt").read_bytes()).hexdigest()
        == expected
    )
    monkeypatch.setattr(fleet, "prepare", weather)
    monkeypatch.setattr(fleet.Book, "_cache", fleet.Book())
    monkeypatch.setattr(fleet, "_STARTS", {})
    pilot, kw = packaged("predict", "cpu")
    assert pilot.arm == "predict" and not pilot.model.training
    data = W.fly(pilot, range(4), **kw)
    assert len(data) == 4 and data.km.notna().all()
    assert not pilot.camera.pending.any() and not pilot.camera.frame.any()
