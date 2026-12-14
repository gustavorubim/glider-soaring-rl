"""Replay, physics and policy isolation checks for the instrument study."""

import csv
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from cockpit import ARMS, NAMES, WIDTH, Fix, InstrumentsV1, Packet, Receiver, glide, polar, speed
from cockpit_eval import MODELS, launches, selection
from cockpit_polar import check
from cockpit_replay import DOC, fixture_task, from_export, recorded, validate_replay
from cockpit_stress import override, stack
from cockpit_train import SEEDS, make_vec
from pilot_inputs import Navigation

NAV = Navigation(0.0, 10000, 19000, 19000, True, 3600, 150, ((9000, math.pi / 2),), 500)


def sample(t=0, mc=1.0):
    return Fix(
        t,
        NAV,
        tuple(
            Packet(k, t, t, v)
            for k, v in (
                ("gps", (0, 24 * t, 0, 24)),
                ("air", (1000, 24, 0, 0.5, 0.3)),
                ("wind", (0, 0)),
                ("vario", (1.5, 2.0)),
                ("setting", (mc, 0, 1.0, 0)),
                ("cloud", (np.float32(0.5),) * 49),
            )
        ),
    )


def test_frozen_schema_and_missing_mc():
    assert len(set(NAMES)) == len(NAMES) == WIDTH == 107
    vectors = {a: InstrumentsV1(a).observe(sample(mc=0)) for a in ARMS}
    for arm, x in vectors.items():
        assert x.dtype == np.float32 and np.isfinite(x).all()
        assert x[NAMES.index("mc")] == 0
        assert x[NAMES.index("setting_valid")] == (arm != "m0")
        assert x[NAMES.index("cloud_valid")] == (arm == "visual")
        assert bool(x[14:63].any()) == (arm == "visual")
        assert bool(x[NAMES.index("can_track")]) == (arm not in ("m0", "m1"))
    box = InstrumentsV1("m2")
    assert box.observe(override(sample(), "missing"))[NAMES.index("setting_valid")] == 0
    assert box.display["mc"] is box.display["stf"] is None


def test_time_order_faults_and_reset():
    bus = Receiver()
    f = sample()
    bus.receive(f)
    data, fresh, _ = bus.receive(replace(f, tick=1))
    assert not fresh and "vario" in data
    for i in range(2, 17):
        data, _, _ = bus.receive(Fix(i, NAV, ()))
        assert ("setting" in data) == (i <= 15)
        assert ("wind" in data) == (i <= 8)
        assert ("vario" in data) == (i <= 2)
    data, fresh, _ = bus.receive(sample(17, 0))
    assert data["setting"][0] == 0 and "setting" in fresh
    for bad in (
        replace(f, tick=19),
        replace(f, tick=18, flight="changed"),
        replace(f, tick=18, datum="AGL"),
        f,
    ):
        with pytest.raises(ValueError):
            bus.receive(bad)
    for pkt in [
        Packet("wind", 1, 0, (2, 0)),
        Packet("gps", 0, 1, None),
        Packet("vario", 0, 0, (np.nan, 1)),
        Packet("setting", 0, 0, (-1, 0, 1, 0)),
    ]:
        with pytest.raises(ValueError):
            Receiver().receive(Fix(0, NAV, (pkt,)))
    box = InstrumentsV1("thermal")
    vec = box.observe(f)
    for i in range(1, 30):
        box.observe(sample(i))
    assert len(box.climbs) == 1
    box.reset()
    np.testing.assert_array_equal(vec, box.observe(f))


def test_zero_setting_and_glide_energy():
    v, g, sink = speed(polar(), 0.0, 0.0, 0.0)
    assert v == pytest.approx(g) and 20 < v < 34
    assert speed(polar(), 1.0, 0.0, 0.0)[0] > v
    assert speed(polar(), 0.0, -7.0, 0.0)[0] > v
    assert speed(polar(), 0.0, 0.0, 35.0) is None
    assert speed(polar(), 0.0, -34.0, 0.0) is None
    first, finish = glide(NAV, 1000, 24, (0, 0), polar(), 0)
    assert first[3] == pytest.approx(700 - 10000 * sink / g)
    assert finish == pytest.approx(700 - 18500 * sink / g)
    assert glide(NAV, 1000, 26, (0, 0), polar(), 0)[1] - finish == pytest.approx(100 / 19.62)
    assert glide(NAV, 1000, 24, (5, 0), polar(), 0)[0][1] < 0
    assert glide(NAV, 1000, 24, (50, 0), polar(), 0) == (None, None)


def test_pinned_polar_and_crosswind():
    result = check(pd.read_csv(DOC / "polar.csv"))
    assert result.error.isna().sum() == 30
    with pytest.raises(ValueError):
        polar(0, 0)


def test_xcsoar_stream_and_golden_vectors():
    with (DOC / "xcsoar.csv").open() as f:
        rows = [{k: float(v) if v else None for k, v in r.items()} for r in csv.DictReader(f)]

    def decode(data):
        return list(
            from_export(
                data,
                fixture_task,
                origin=(28.4, -81.7),
                declination=None,
                capacity=90,
                automatic=0,
                flight="synthetic",
            )
        )

    fixes = decode(rows)
    golden = json.loads((DOC / "xcsoar-replay.json").read_text())
    assert len(fixes) == golden["frames"] == 87 and golden["present"]["te"] == 0
    for arm in ARMS:
        assert validate_replay(fixes, arm) == golden["hashes"][arm]
    assert decode(rows[:15]) == fixes[:15]
    with pytest.raises(ValueError):
        decode(rows[:4] + [rows[0]])
    with pytest.raises(ValueError):
        Fix.decode('{"schema":"v0"}')


def test_response_masks_and_future_independence():
    events = [recorded(sample(i)) for i in range(24)]
    for arm in ARMS:
        zero, _ = stack(events, arm, "zero")
        high, _ = stack(events, arm, "high")
        assert np.array_equal(zero, high) == (arm == "m0")
        altered = [override(f, "missing") if f.tick >= 15 else f for f in events]
        np.testing.assert_array_equal(
            stack(altered, arm, "normal")[0][:8], stack(events, arm, "normal")[0][:8]
        )


def test_packets_do_not_steer_the_aircraft():
    cases = [make_vec(arm, "night:ordinary", "changing") for arm in ("baseline", "m2", "visual")]
    try:
        for vec in cases:
            vec.seed(170110123)
            vec.reset()
        for i in range(68):
            for vec in cases:
                vec.step(np.array([[0.4, -0.25]], np.float32))
            states = [v.venv.venv.envs[0].unwrapped.state for v in cases]
            assert all(
                (s.x, s.y, s.alt, s.airspeed, s.bank)
                == (states[0].x, states[0].y, states[0].alt, states[0].airspeed, states[0].bank)
                for s in states
            )
            if i == 62:
                assert cases[1].venv.venv.envs[0].env.pipeline.box.bus.latest["vario"].sample == 59
    finally:
        for vec in cases:
            vec.close()


def test_protocol_and_selection():
    ids = set(SEEDS)
    for name, count in [("validation", 36), ("test", 120), ("stress", 12)]:
        group = {c[3] for c in launches(name)}
        assert len(group) == count and ids.isdisjoint(group)
        ids.update(group)
    df = pd.DataFrame(
        [
            dict(
                arm=a,
                train_seed=s,
                score_time=(0 if a in ("baseline", "practice", "m0") else 1),
                safe=int(a == "thermal"),
            )
            for a, s in MODELS
        ]
    )
    choice = selection(df)
    assert choice["nominee"] == "thermal" and choice["representatives"]["m0"] == SEEDS[1]
