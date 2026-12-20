"""Centring options, the learned centre, memory networks and the sealed test of the sensing study."""

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "tests")]

import world_sense as W  # noqa: E402
import world_sense_centre as C  # noqa: E402
import world_sense_report as R  # noqa: E402
import world_sense_study as Study  # noqa: E402
import world_sense_weather as Weather  # noqa: E402
from test_world import lone, weather  # noqa: E402
from world_pilot import CleanMapped, packaged, verify_core  # noqa: E402
from world_transfer import digest  # noqa: E402

from soaring_rl.world import fleet, policy  # noqa: E402
from soaring_rl.world import flight as f  # noqa: E402


@pytest.fixture
def synthetic(monkeypatch):
    monkeypatch.setattr(fleet, "prepare", weather)
    monkeypatch.setattr(fleet.Book, "_cache", fleet.Book())
    monkeypatch.setattr(fleet, "_STARTS", {})


def circling(**options):
    s, p, _ = lone()
    for k, v in options.items():
        p[f.Q["kf_" + k]] = v
    f.begin_circle(s, f.RIGHT)
    s[f.S["netto"]], s[f.S["tas"]], s[f.S["bank"]] = 3.0, 28.0, 0.6
    return s, p


def test_filter_options_are_off_at_zero():
    s, p = circling()
    t, q = circling(noise=0.2)
    u, r = circling(noise=1e9)
    start = u[[f.S[k] for k in ("ew", "er", "ex", "ey")]].copy()
    for a, b in ((s, p), (t, q), (u, r)):
        f.core_kf(a, b)
    np.testing.assert_array_equal(s, t)
    # With endless noise the filter keeps whatever centre it is given.
    np.testing.assert_allclose(u[[f.S[k] for k in ("ew", "er", "ex", "ey")]], start, atol=1e-4)


def test_lag_moves_the_reading_back_along_the_turn():
    """A delayed reading belongs where the glider was, so the estimate must differ by about speed times delay."""
    (s, p), (t, q) = circling(), circling(lag=1.5)
    s[f.S["bank"]] = t[f.S["bank"]] = 0.0
    back = t.copy()
    back[f.S["gy"]] -= 28.0 * 1.5  # flying north
    f.core_kf(t, q)
    f.core_kf(back, p)
    for k in ("ew", "er", "ex", "ey"):
        assert t[f.S[k]] == pytest.approx(back[f.S[k]], abs=1e-9)


@pytest.mark.parametrize("name", ["gru", "xl"])
def test_carried_memory_trains_on_what_it_flew(name):
    torch.manual_seed(0)
    net, T, n = W.MEMORY[name]().eval(), 40, 5
    tok = torch.randn(T, n, W.TOKEN)
    ended = torch.rand(T, n) < 0.08
    ctx = first = net.start(n, "cpu")
    flown = []
    with torch.no_grad():
        for t in range(T):
            out, ctx = net.step(tok[t], ctx)
            flown.append(out)
            ctx = net.reset(ctx, ended[t])
        torch.testing.assert_close(torch.stack(flown), net.sequence(tok, first, ended), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", ["window", "former"])
def test_windows_forget_the_last_flight(name):
    torch.manual_seed(0)
    net = W.MEMORY[name]().eval()
    with torch.no_grad():
        used = net.start(2, "cpu")
        for _ in range(10):
            used = net.push(torch.randn(2, W.TOKEN), used)
        used = net.reset(used, torch.tensor([True, True]))
        tok = torch.randn(2, W.TOKEN)
        torch.testing.assert_close(net.step(tok, used)[0], net.step(tok, net.start(2, "cpu"))[0])


def test_new_parts_start_without_effect():
    torch.manual_seed(0)
    base = policy.Pilot().eval()
    x = torch.randn(6, W.cockpit.WIDTH)
    plain = W.Thinker(base).heads(x)
    wide = W.widen(base, 39)
    for a, b in zip(plain, W.Thinker(wide).heads(torch.cat((x, torch.randn(6, 39)), 1)), strict=True):
        torch.testing.assert_close(a, b)
    for k in W.MEMORY:
        net = W.Thinker(base, k)
        for a, b in zip(plain, net.heads(x, torch.randn(6, net.memory.out)), strict=True):
            torch.testing.assert_close(a, b)


class Fake:
    """A glider whose true best centre lies at a known offset."""

    def __init__(self, offset, now=(0.0, 0.0)):
        self.st = np.zeros((1, f.NS))
        self.st[0, [f.S["gx"], f.S["gy"]]] = 5000.0, -2000.0
        self.st[0, [f.S["ex"], f.S["ey"]]] = 5000.0 + now[0], -2000.0 + now[1]
        e, n = np.meshgrid(C.GRID, C.GRID, indexing="ij")
        self.lift = 3 * np.exp(-((e - offset[0]) ** 2 + (n - offset[1]) ** 2) / 200.0**2)


def mapped(flt, hold=0.0):
    c = C.Mapped.__new__(C.Mapped)
    grid = torch.as_tensor(flt.lift[None] / 3, dtype=torch.float32).flatten(1)

    class Net:
        def __getitem__(self, k):
            return (lambda z: grid) if isinstance(k, slice) else type("E", (), {"embed": staticmethod(lambda a, b: a)})

    c.net, c.device, c.hold, c.ctx = Net(), "cpu", hold, (torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool))
    return c(flt, np.array([0]))[0]


def test_learned_centre_points_at_the_best_circle():
    """East stays east, and the parabola finds a peak between grid points."""
    x, y, w = mapped(Fake((75.0, -130.0)))
    assert (x - 5000, y + 2000) == pytest.approx((75, -130), abs=6)
    assert w == pytest.approx(3, abs=0.2)


def test_learned_centre_resists_jumping():
    flt = Fake((0.0, 0.0), now=(-240.0, 0.0))
    e, n = np.meshgrid(C.GRID, C.GRID, indexing="ij")

    def core(x, top):
        return top * np.exp(-((e - x) ** 2 + n**2) / 90.0**2)

    flt.lift = core(-240, 2.0) + core(240, 2.4)
    assert mapped(flt)[0] > 5200
    x, _, w = mapped(flt, hold=0.5)
    assert x < 4800
    assert w == pytest.approx(2.0, abs=0.1)  # the reported lift carries no penalty


def test_supplied_centre_changes_only_circling_gliders(synthetic):
    flt = W.Air(8, seed=3, reward=dict(fleet.REWARD), centre=lambda flt, due: np.tile((11.0, 22.0, 2.0), (len(due), 1)))
    flt.st[:, f.S["mode"]] = f.CRUISE
    flt.st[:3, f.S["mode"]] = f.LEFT
    before = flt.st.copy()
    flt.recentre()
    assert (flt.st[:3][:, [f.S["ex"], f.S["ey"], f.S["ew"]]] == (11, 22, 2)).all()
    np.testing.assert_array_equal(flt.st[3:], before[3:])


def test_pass_rule():
    def case(score, normal=0.0, missed=0.0, speed=(0.0, -1.0, 1.0)):
        panels = {p: dict(finish=[normal, 0, 0], no_field=[missed, 0, 0], speed=list(speed)) for p in R.MAIN}
        return dict(score=list(score), panels=panels)

    assert R.judge("learned", case((2, 1, 3)))[0]
    assert not R.judge("learned", case((2, -0.1, 4)))[0]
    assert not R.judge("learned", case((2, 1, 3), normal=-1.1))[0]
    assert not R.judge("learned", case((2, 1, 3), missed=0.3))[0]
    assert R.judge("pace20", case((-0.4, -1, 0), speed=(1.2, 0.2, 2)))[0]
    assert not R.judge("pace20", case((2, 1, 3), speed=(0.9, 0.2, 2)))[0]
    assert R.judge("info-now", case((9, 8, 10)))[0] is None


def test_sealed_days_are_new():
    rows = json.loads((ROOT / "docs/world/sensing/weather.json").read_text())
    days = {d for _, d, _ in rows["loaded"] + rows["missing"]}
    assert len(days) == 96
    assert len(rows["loaded"]) == 93
    assert not set(rows["sites"]) & {"florida", "georgia", "texas", "illinois", "kansas"}
    for name in ("frontier/weather.json",):
        old = json.loads((ROOT / "docs/world" / name).read_text())
        assert not set(rows["sites"]) & set(old["sites"])
    assert all(dt.datetime.strptime(d, "%Y%m%d").year == 2022 for d in days)
    assert {"sensing"} == {s for *_, s in rows["loaded"]}
    assert Weather.ARCHIVE.name not in Weather.USED


def test_arms_name_their_differences():
    assert Study.FILTER
    assert Study.ARMS["control"] == {}
    assert math.isclose(Study.STEPS, 10_485_760)
    assert all(Study.ARMS[k].get("parent") == "upper" for k in Study.ARMS if k.startswith("info"))


def test_promoted_pilot_is_the_sealed_one():
    docs = ROOT / "docs/world/sensing"
    lock, sealed = (json.loads((docs / f"{k}.json").read_text()) for k in ("freeze", "sealed"))
    against = sealed["against"]["wide"]
    assert sealed["promote"] and not sealed["broken"] and sealed["centring_confirmed"]
    assert against["score"][1] > 0 and against["panels"]["normal"]["speed"][0] >= -lock["rule"]["speed_loss"]
    assert digest(ROOT / "models/world/core.pt") == lock["pilots"]["learned-4"]
    assert digest(ROOT / "models/world/core-finder.pt") == lock["centre"]


def test_packaged_pilot_flies_with_its_finder(synthetic):
    pilot, settings = packaged("core")
    d = W.fly(pilot, range(6), **settings)
    assert len(d) == 6 and d.km.notna().all()
    assert settings["centre"].ctx is not None  # the finder has been reading the flights


def test_core_release_settings_and_history_reset(synthetic):
    lock = json.loads((ROOT / "models/world/core-lock.json").read_text())
    pilot, settings = packaged()
    assert lock["default"] == "core" and type(pilot) is W.Flyer
    assert W.SECONDS == lock["decision_seconds"] == 10
    assert settings["every"] == lock["map_every_decisions"] == 24
    assert settings["centring"] == {"miss": lock["centring_miss"]}
    finder = settings["centre"]
    assert isinstance(finder, CleanMapped) and finder.hold == lock["finder_hold"]
    air = W.Air(2, queue=list(range(4)), seconds=W.SECONDS, reward=dict(fleet.REWARD), **settings)
    finder.push(air, np.array([], dtype=int))
    prior = finder.ctx[0][1, -1].clone()
    air.ended[0] = True
    air.st[0, f.S_DONE] = 1
    air.st[0, f.S_OUTCOME] = f.FIELD
    air.finish()
    history, valid = finder.ctx
    assert not valid[0].any()
    assert valid[1].sum() == 2
    torch.testing.assert_close(history[1, -2], prior, atol=0, rtol=0)
    finder.push(air, np.array([], dtype=int))
    assert valid.shape == finder.ctx[1].shape
    assert finder.ctx[1].sum(1).tolist() == [1, 3]


def test_core_lock_rejects_changed_weights(tmp_path):
    directory = ROOT / "models/world"
    verify_core(directory, "predict")
    (tmp_path / "core-lock.json").write_bytes((directory / "core-lock.json").read_bytes())
    (tmp_path / "core.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="core.pt"):
        verify_core(tmp_path, "core")
