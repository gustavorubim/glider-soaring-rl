"""Decision aids get delivered instruments, and only the held-out winner may ship."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments")]

import world_sense as W  # noqa: E402
import world_trust as study  # noqa: E402
import world_trust_policy as A  # noqa: E402
import world_trust_report as report  # noqa: E402

from soaring_rl.world import cockpit  # noqa: E402
from soaring_rl.world import flight as f  # noqa: E402

DOCS = report.DOCS


def test_online_matches_at_eta_once_and_resets():
    a = A.Calibration(3, [0.0, 0.8, 1.0])
    obs = np.zeros((3, cockpit.WIDTH))
    st = np.zeros((3, f.NS))
    st[:, : f.INSTRUMENT] = np.nan
    course = np.tile([1.0, 0.0], (3, 1))
    forecast = np.ones((3, 7, 8))
    ids = np.arange(3)
    np.testing.assert_allclose(a.issue(ids, st, course, 30 * forecast, forecast), 0.8)
    obs[:, 19] = [1 / 3, -1 / 3, 1 / 3]
    st[:2, f.S_GX] = 1000
    for _ in range(2):
        a.update(st, obs)
        assert not a.evidence.any()
    a.update(st, obs)
    assert a.matches == 2
    assert a.evidence[0, 0] > 0 and a.evidence[1, 0] < 0 and not a.evidence[2].any()
    a.update(st, obs)
    assert a.matches == 2 and 0 < a.evidence[0, 0] < 1
    scale = a.issue(ids, st, course, 30 * forecast, forecast)
    assert scale[0] > scale[2] > scale[1] >= 0
    a.reset(np.array([True, False, False]))
    assert not a.evidence[0].any() and not a.queue[0].any()
    assert a.evidence[1].any() and a.queue[1].any()


def test_risk_monotone_and_field_geometry():
    obs = np.zeros((2, cockpit.WIDTH))
    obs[:, 12] = [0.4, 1.3]
    fields = obs[:, A.FIELDS : A.FIELDS + 12].reshape(2, 3, 4)
    fields[:, :, 0] = np.tanh(3500 / 5000)
    fields[:, :, 1] = np.tanh(1800 / 5000)
    eta = np.full((2, 7, 8), 120.0)
    lower = np.full((2, 7), -0.3)
    reserve, field = A.recovery(obs, eta, lower)
    np.testing.assert_allclose(reserve[:, 0], [-36, 864])
    assert (field[:, 6] > field[:, 0]).all()
    bad = A.risk_score(0, 0, obs, eta, eta * 0, lower)
    good = A.risk_score(0, 0, obs, eta, eta * 0, lower / 2)
    assert (bad < good).all() and (bad[0] < bad[1]).all()
    assert (bad[:, 0] < bad[:, 6]).all()


def test_unchanged_predictive_steering_rule():
    rng = np.random.default_rng(145)
    offset = rng.uniform(-0.6, 0.6, 32)
    pred = rng.normal(size=(32, 7, 8, 2)).astype(np.float32)
    _, _, benefit, cost = A.summary(pred, offset)
    value = pred[..., 0] + 1.5 * torch.from_numpy(pred[..., 1]).sigmoid().numpy()
    score = (
        value.mean(2)
        + 0.45 * value.max(2)
        - 0.58 * A.ANGLE**2
        - 0.40 * (A.ANGLE - offset[:, None]) ** 2
    )
    r, c, j, gain = A.choices(score, offset)
    expected = np.clip(2.5 * gain, 0, 0.85) * np.clip(A.ANGLE[j] - offset, -0.36, 0.36)
    np.testing.assert_allclose(A.adjustment(benefit - cost, offset), expected, atol=1e-6)
    assert np.all(np.abs(expected) <= 0.306001)


@pytest.mark.parametrize("arm", A.ARMS)
def test_only_proposal_can_change_with_hidden_columns_masked(arm, monkeypatch):
    class Stub:
        memory = None

        def to(self, _):
            return self

        def eval(self):
            return self

    class Clouds:
        def __init__(self, n, mode):
            self.visible = False

        def read(self, flt, obs):
            c = np.zeros((len(obs), 15, 6), np.float32)
            if self.visible:
                c[:, 2] = [1000, 15, 0.2, 0.3, 0.4, 1]
            return c

        def reset(self, ended):
            pass

    obs = np.zeros((3, cockpit.WIDTH), np.float32)
    obs[:, 3] = 1
    obs[:, 22] = [-1, -1, 1]
    st = np.zeros((3, f.NS))
    st[:, : f.INSTRUMENT] = np.nan
    st[:, f.S_TAS] = 28
    flt = SimpleNamespace(n=3, st=st, course=lambda: np.tile([1.0, 0.0], (3, 1)))
    kind = np.array([f.CRUISE, f.LEFT, f.CRUISE])
    act = np.full((3, 5), 0.13)
    monkeypatch.setattr(W.Flyer, "__call__", lambda *a: (kind.copy(), act.copy()))
    monkeypatch.setattr(A, "Optics", Clouds)
    params = {"prior": [0.0, 0.8, 1.0]}
    for name, width in (("confidence", 30), ("risk", 17)):
        params[name] = dict(width=width, state=A.head(width).state_dict())
    actor = A.Pilot(Stub(), A.P.network(), params, arm, "mixed", "cpu")
    np.testing.assert_array_equal(actor(obs, flt)[1], act)
    actor.camera.visible = True
    mode, out = actor(obs, flt)
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(mode, kind)
    np.testing.assert_array_equal(out[1:], act[1:])
    np.testing.assert_array_equal(out[:, 1:], act[:, 1:])
    actor.reset(np.ones(3, bool))


def test_validation_selection_and_no_substitution():
    def change():
        panels = {
            p: dict(finish=[1], reserve=[1], speed=[0], no_field=[0]) for p in study.R.CONFIRM
        }
        return dict(
            panels=panels, score=[1, 0.1, 2], by_seed=[1, 1, 1, 1, -1], degraded=dict(score=[0])
        )

    val = {a + "-" + b: change() for a in A.ARMS for b in report.BASES}
    assert report.select(val) == "confidence"
    val["risk-predict"]["score"][0] = 3
    assert report.select(val) == "risk"
    val["risk-core"]["panels"]["mixed"]["no_field"] = [0.26]
    val["online-predict"]["degraded"]["score"][0] = 0.1
    assert report.select(val) == "online"
    assert not report.decision(val, val, "online")
    val["online-predict"]["score"][1] = 0
    assert report.decision(val, val, "online") == ["interval vs predict"]
    with pytest.raises(ValueError):
        report.decision(val, val, "confidence")


def test_locked_results_and_receipts():
    def read(k):
        return json.loads((DOCS / k).read_text())

    val, lock, final = map(read, ("val.json", "freeze.json", "trust.json"))
    name = report.select(val["changes"])
    assert name == lock["nominee"] == final["nominee"]
    assert len(set(lock["seeds"])) == 5 and lock["first"] == 993000000
    assert len(val["archived"]) == 30 and not final["archived"]
    dates = {r[1] for r in read("weather.json")["loaded"]}
    past = json.loads((DOCS.parent / "routes/weather.json").read_text())
    assert len(dates) >= 72 and not dates.intersection(r[1] for r in past["loaded"])
    for split, doc, n in (("val", val, 60), ("trust", final, 115)):
        expected = {f"{split}/{p}--{a}-{s}.csv" for a, p, s in study.jobs(split, name)}
        assert len(expected) == n and expected == set(doc["receipts"])
    for k, h in lock["files"].items():
        if k.startswith(("models/", "docs/")):
            assert hashlib.sha256((ROOT / k).read_bytes()).hexdigest() == h
    bad = report.decision(val["changes"], final["changes"], name)
    assert final["failures"] == bad and final["promote"] == (not bad)
    cases = read("demo/cases.json")
    assert cases["nominee"] == name
    for case in ("gain", "loss"):
        assert set(cases[case]) == set(study.ALL)
        assert len({v["result"]["seed"] for v in cases[case].values()}) == 1
        for a, row in cases[case].items():
            assert row["result"]["seed"] in range(992000000, 992000256)
            path = DOCS / f"demo/{case}-{a}.csv"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["scored"]
            if a in (name, "predict"):
                assert (row["result"]["outcome"] == 1) == ((case == "gain") == (a == name))
