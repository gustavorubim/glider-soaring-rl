"""Synthetic schedules, response masks and paired concordance."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import world_dec23_dayfade as m  # noqa: E402


class FC:
    available = True
    issued_s = -10800
    published_s = received_s = -60
    turn_sink_mps = 1.0

    def __init__(self, start):
        self.asof_s = start

    def sample(self, x, y, t, *, names):
        assert names == ("net_mps", "uncertainty_mps")
        return dict(
            valid=np.ones_like(t, bool),
            clipped=np.zeros_like(t, bool),
            net_mps=0.5 - (t - self.asof_s) / 3600 - x / 120000,
            uncertainty_mps=np.full_like(t, 0.1),
        )


PATH = [[0, 0], [18000, 0], [18000, 6000]]


def test_schedule():
    x, y, t = m.schedule(PATH, 8000, 10000)
    assert (x[15], y[15]) == (18000, 0) and (x[-1], y[-1]) == (18000, 6000)
    assert t[-1] - t[0] == 1152
    assert m.schedule(PATH, 8000, 500)[-1][-1] == 8500


@pytest.mark.parametrize(
    "path",
    [
        [],
        [[0, 0]],
        [[1, 2], [0, 0]],
        [[0, 0], [0, 0]],
        [[0, 0], [1, np.nan]],
        [[0, 0, 0], [2, 3, 4]],
    ],
)
def test_geometry(path):
    with pytest.raises(ValueError):
        m.schedule(path, 1, 1800)


@pytest.mark.parametrize("time,limit", [(-1, 1800), (33000, 1200), (0, 0), (0, float("nan"))])
def test_times(time, limit):
    with pytest.raises(ValueError):
        m.schedule(PATH, time, limit)


def test_routing():
    d = m.predict(FC(8000), PATH, 8000, 9000)
    assert d["delay_usable"] and not d["lost_usable"]
    active, fixed, origin, shifted = [d["profiles"][k] for k in m.PROFILES]
    assert active["risk"] == pytest.approx(fixed["risk"] + origin["risk"])
    assert active["low"] < active["risk"] < active["high"]
    assert shifted["risk"] - active["risk"] == pytest.approx(0.2)
    assert active["final"] > active["first"] and active["last_s"] == d["clock"]


def test_clocks_and_no_fill():
    assert not m.predict(FC(7139), PATH, 7139, 9000)["delay_usable"]
    d = m.predict(FC(32000), PATH, 32000, 9000)
    assert d["profiles"]["moving"]["risk"] is None and d["profiles"]["static"]["risk"] is not None
    p = m.predict(FC(100), [[0, 0], [64000, 0]], 100, 10000)["profiles"]
    assert p["shifted"]["risk"] is None and p["moving"]["risk"] is not None
    fc = FC(100)
    fc.available = False
    fc.sample = None
    assert m.predict(fc, PATH, 100, 1000)["profiles"] == {}
    fc.available = True
    fc.received_s = 101
    with pytest.raises(ValueError):
        m.predict(fc, PATH, 100, 1000)


@pytest.mark.parametrize("bad", [np.inf, np.nan])
def test_missing_corner(bad):
    vals = np.ones(21)
    vals[9] = bad
    a = m.summarize(vals, np.ones(21), np.ones(21, bool), np.zeros(21, bool), np.arange(21))
    assert a["risk"] is None and not a["mask"][9]


@pytest.mark.parametrize(
    "pred,expected", [([0, 1, 2], 1.0), ([2, 1, 0], 0.0), ([1, 1, 1], 0.5), ([1, 2, 2], 0.75)]
)
def test_direction(pred, expected):
    assert m.auc(m.order(np.array(pred)), np.array([[0, 0, 1]]), np.ones((1, 3)))[0] == expected


def test_paired():
    y = np.broadcast_to([0, 1, 0, 1] * 4, (2, 5, 16)).copy()
    s = {k: np.ones(16) for k in m.SCORES}
    s["moving"] = y[0, 0].copy()
    a = m.inference(y, s, np.arange(16) // 2, 80)
    assert a["win"] and a["contrasts"]["origin"]["ci975"] == [0.5, 0.5]
    s["origin"] = s["moving"]
    assert not m.inference(y, s, np.arange(16) // 2, 80)["win"]
    with pytest.raises(ValueError):
        m.inference(y[:, :4], s, np.arange(16) // 2, 80)
    with pytest.raises(ValueError):
        m.inference(y * 0, s, np.arange(16) // 2, 80)
