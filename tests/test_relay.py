"""Check switching, input parity and the frozen comparison."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from relay_plan import choices, fit
from relay_report import analyze
from relay_train import DOC, SEEDS, Relay, digest, files, policy, regional
from stride_train import plane


def test_locked_gate_matches_manager_then_switches():
    args = ("20230202", 468000001, 60, "normal")
    e = Relay(*regional(*args), 0)
    ref = plane("strategic", args[0], args[1], args[3], args[2])
    m = policy("strategic", SEEDS[0], *files()["strategic", SEEDS[0]])[0]
    x = e.reset(seed=args[1])[0]
    y = ref.reset(seed=args[1])[0]
    a = m.predict(y, deterministic=True)[0]
    for tick in range(32):
        np.testing.assert_array_equal(x, y)
        x = e.step(2 if tick == 0 else 1)[0]
        y = ref.step(a)[0]
        assert e.index == 2
    np.testing.assert_array_equal(x, y)
    e.step(1)
    assert e.index == 1
    e.close()
    ref.close()


def test_held_out_forecast_and_scores():
    plan = json.loads((DOC / "plan.json").read_text())
    m = fit()
    assert len(m["scores"]) == 12 and m["selected"] == plan["selected"]
    assert choices(m) == plan["choices"]
    scores, ci = analyze()
    pd.testing.assert_frame_equal(scores, pd.read_csv(DOC / "summary.csv", index_col=[0, 1]))
    pd.testing.assert_frame_equal(ci, pd.read_csv(DOC / "intervals.csv"))
    meta = json.loads((DOC / "training.json").read_text())
    assert meta["protocol"] == digest(DOC / "protocol.md")
    d = pd.read_csv(DOC / "switches.csv")
    assert (
        d[["autonomous", "cockpit", "mixed", "strategic"]].sum(axis=1) == np.ceil(d.seconds / 32)
    ).all()
    locked = d[(d.changes == 0) & (d.strategic > 0)]
    assert not locked.empty
    ref = pd.read_csv(DOC / "controls.csv").query("name=='strategic'")
    for r in locked.itertuples():
        a = ref[
            (ref.seed == r.seed)
            & (ref.panel == r.panel)
            & (ref.train_seed == r.train_seed - 80000000)
        ].iloc[0]
        assert a.seconds == r.seconds and a.outcome == r.outcome
