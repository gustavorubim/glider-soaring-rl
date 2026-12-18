"""Causal cloud corruption, action semantics and PPO supervision."""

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

import world_routes as study  # noqa: E402
import world_routes_camera as optics  # noqa: E402
import world_routes_report as scoring  # noqa: E402
import world_sense as W  # noqa: E402
import world_visual_predict as P  # noqa: E402
import world_visual_sensor as V  # noqa: E402
from test_world import lone, weather  # noqa: E402
from world_routes_policy import Ranked, Ranker, apply_track, inputs  # noqa: E402
from world_routes_train import auxiliary, gae  # noqa: E402
from world_routes_weather import DOCS  # noqa: E402

from soaring_rl.world import cockpit, fleet  # noqa: E402
from soaring_rl.world import flight as f  # noqa: E402


def fake(n=1):
    st = np.zeros((n, f.NS))
    obs = np.zeros((n, cockpit.WIDTH))
    obs[:, 9], obs[:, 12], obs[:, V.TOP] = 1, 0.8, 0.9
    flt = SimpleNamespace(
        st=st,
        pr=None,
        sky=None,
        names=[dict(seed=889 + i) for i in range(n)],
        book=SimpleNamespace(W=None),
        course=lambda: np.tile([0.0, 1.0], (n, 1)),
    )
    return flt, obs


def scene(ids, st, *args):
    out = np.zeros((len(ids), V.BINS, 4))
    out[:, :, 1] = np.pi / 4
    out[:, :, 2] = 0.09 if st[ids[0], f.S_DX] == 0 else 0.19
    return out


def test_aged_camera_uses_original_pose_and_clears_history(monkeypatch):
    monkeypatch.setattr(V, "expose", scene)
    flt, obs = fake(2)
    cam = optics.Optics(2, "stale")
    for tick in range(7):
        flt.st[:, f.S_GY] = 50 * tick
        assert not cam.read(flt, obs).any()
    flt.st[:, f.S_GY] = 350
    got = cam.read(flt, obs)
    assert got[0, 0, 0] == pytest.approx(650)
    assert got[0, 0, 5] == pytest.approx(3.5)
    cam.reset(np.array([True, False]))
    got = cam.read(flt, obs)
    assert not got[0].any()
    assert got[1, 0, 5] == 4
    assert not cam.history[0, :-1].any()
    assert not cam.pending[0].any()


def test_false_view_replaces_only_camera(monkeypatch):
    monkeypatch.setattr(V, "expose", scene)
    monkeypatch.setattr(optics, "expose", scene)
    flt, obs = fake()
    st = flt.st.copy()
    for mode, size in (("clean", 0.09), ("false", 0.19)):
        cam = optics.Optics(1, mode)
        assert not cam.read(flt, obs).any()
        got = cam.read(flt, obs)
        assert got[0, 0, 2] == pytest.approx(size * 12)
        np.testing.assert_array_equal(flt.st, st)


def test_sparse_and_outage(monkeypatch):
    monkeypatch.setattr(V, "expose", scene)
    monkeypatch.setattr(optics, "expose", scene)
    flt, obs = fake(128)
    cam = optics.Optics(128, "sparse")
    cam.read(flt, obs)
    cells = cam.read(flt, obs)[:, :, 2] > 0
    assert 0.43 < cells.mean() < 0.57
    cam = optics.Optics(128, "mixed")
    cam.outage[:] = 6
    for _ in range(18):
        assert not cam.read(flt, obs).any()
    assert cam.read(flt, obs).sum() == 0
    assert cam.read(flt, obs).any()


def test_policy_cannot_read_hidden_state_and_starts_at_predictive_ranking():
    s, _, _ = lone()
    obs = np.ones((1, cockpit.WIDTH), np.float32)
    clouds = np.full((1, V.BINS, 6), 0.4, np.float32)
    act = np.full((1, 5), 0.1)
    idx = np.array([0])
    x, ctx = inputs(idx, obs, s[None], clouds, act, "cpu")
    s[: f.INSTRUMENT] = np.nan
    xx, cc = inputs(idx, obs, s[None], clouds, act, "cpu")
    torch.testing.assert_close(xx, x)
    torch.testing.assert_close(cc, ctx)
    model = Ranker()
    logits, pred = model(x, ctx)
    v = pred[..., 0] + 1.5 * pred[..., 1].sigmoid()
    expected = v.mean(2) + 0.45 * v.amax(2) - model.cost(ctx)
    torch.testing.assert_close(logits * 0.14, expected)
    assert logits.shape == (1, len(P.TRACKS))


def test_ranking_gradients_and_terminal_boundary():
    model = Ranker()
    ctx = torch.zeros(3, 8)
    logits, pred = model(torch.zeros(3, 7, 8, P.WIDTH), ctx)
    target = torch.zeros(3, 7, 8)
    target[:, 1] = 3
    a, b = auxiliary(model, ctx, pred, logits, target)
    (a + b).backward()
    assert model.point[-1].weight.grad.abs().sum() > 0
    assert model.rank[-1].weight.grad.abs().sum() > 0
    rewards = torch.tensor([[1.0], [100.0]])
    values = torch.zeros(3, 1)
    out = gae(rewards, torch.tensor([[True], [False]]), values)
    torch.testing.assert_close(out, rewards)


def test_bounded_cruise_only():
    act = np.full((4, 5), 0.05)
    apply_track(np.array([1, 2, 3]), act, np.array([0, 3, 6]))
    np.testing.assert_allclose(act[:, 0], [0.05, 0.05 - 0.252, 0.05, 0.05 + 0.252])
    assert (act[:, 1:] == 0.05).all()


def test_no_detections_exact_core_fallback(monkeypatch):
    monkeypatch.setattr(fleet, "prepare", weather)
    monkeypatch.setattr(fleet.Book, "_cache", fleet.Book())
    monkeypatch.setattr(fleet, "_STARTS", {})
    monkeypatch.setattr(V, "expose", lambda ids, *a: np.zeros((len(ids), V.BINS, 4)))
    monkeypatch.setattr(optics, "expose", V.expose)
    p = W.load(ROOT / "models/world/core.pt", "cpu")[0]
    flt = W.Air(8, split="val", reward=dict(fleet.REWARD))
    a, b = W.Flyer(p, "cpu"), Ranked(p, Ranker(), "mixed", "cpu")
    for _ in range(10):
        obs = flt.observe()
        k, act = a(obs, flt)
        j, actual = b(obs, flt)
        np.testing.assert_array_equal(k, j)
        np.testing.assert_array_equal(act, actual)
        _, done = flt.step(k, act)
        b.reset(done)
        flt.finish()


def test_promotion_requires_both_comparisons():
    def comparison():
        panels = {
            name: dict(finish=[1], reserve=[1], speed=[0], no_field=[0]) for name in study.CONFIRM
        }
        return dict(panels=panels, score=[1, 0.1, 2], by_seed=[1, 1, 1, 1, -1])

    val = {name: comparison() for name in ("rank-core", "rank-predict")}
    final = {name: comparison() for name in val}
    assert not scoring.decision(val, final)
    final["rank-predict"]["score"][1] = 0
    assert scoring.decision(val, final) == ["interval vs predict"]
    final["rank-predict"] = comparison()
    final["rank-core"]["panels"]["false"]["finish"] = [-1.1]
    val["rank-predict"]["panels"]["mixed16"]["no_field"] = [0.26]
    final["rank-predict"]["by_seed"][0] = 0
    assert len(scoring.decision(val, final)) == 3


def test_study_receipts_and_decision():
    plan = json.loads((DOCS / "weather.json").read_text())
    assert len({day for _, day, _ in plan["loaded"] if day.startswith("2019")}) == 96
    val = json.loads((DOCS / "val.json").read_text())
    lock = json.loads((DOCS / "freeze.json").read_text())
    result = json.loads((DOCS / "routes.json").read_text())
    assert lock["first"] == 983000000 and set(lock["seeds"]) == {1, 2, 3, 4, 5}
    for split, record, size in (("val", val, 60), ("routes", result, 75)):
        expected = {f"{split}/{p}--{a}-{s}.csv" for a, p, s in study.jobs(split)}
        assert len(expected) == size and set(record["receipts"]) == expected
        for name, effects in record["camera"].items():
            comparison = record["changes"][name + "-core"]
            # Within a gust level the same Core flights cancel exactly.
            for view, effect in effects["panels"].items():
                changes = comparison["panels"]
                diff = changes[view]["finish"][0] - changes[study.WEATHER[view]]["finish"][0]
                assert effect["finish"][0] == pytest.approx(diff)
            reference = comparison["standard"]["score"][0]
            loss = comparison["degraded"]["score"][0] - reference
            assert effects["mixed_minus_standard"][0] == pytest.approx(loss)
    assert len(val["archived"]) == 20 and not result["archived"]
    original = json.loads((DOCS.parent / "visual/val.json").read_text())["receipts"]
    assert all(original[k] == v for k, v in val["archived"].items())
    for k, sha in lock["files"].items():
        if k.startswith(("models/", "docs/")):
            assert hashlib.sha256((ROOT / k).read_bytes()).hexdigest() == sha
    failures = scoring.decision(val["changes"], result["changes"])
    assert failures == result["failures"] and result["promote"] == (not failures)


def test_replay_receipts_and_opposing_outcomes():
    demo = DOCS / "demo"
    cases = json.loads((demo / "cases.json").read_text())
    assert cases["panel"] == "mixed16"
    assert cases["pool"] == [982000000, 982000256]
    for case in ("gain", "loss"):
        pilots = cases[case]
        assert set(pilots) == {"core", "predict", "rank"}
        ids = {v["result"]["seed"] for v in pilots.values()}
        assert len(ids) == 1 and ids.pop() in range(*cases["pool"])
        for arm, item in pilots.items():
            data = (demo / f"{case}-{arm}.csv").read_bytes()
            assert hashlib.sha256(data).hexdigest() == item["scored"]
            if arm != "core":
                assert (item["result"]["outcome"] == f.FINISHED) == (
                    (case == "gain") == (arm == "rank")
                )
