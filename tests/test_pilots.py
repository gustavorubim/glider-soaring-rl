"""The two packaged pilots and the selectable training interfaces share flight contracts."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import day_train as dt
import eval_model
import pilots
import verify_checkpoints
from day_world import Day, Motor


def test_retained_pilots_match_study_lock(monkeypatch, tmp_path):
    files = verify_checkpoints.checkpoints()
    assert len(files) == 8
    assert all(
        path.is_relative_to(verify_checkpoints.ROOT / "models") for path, _ in files.values()
    )
    monkeypatch.setattr(verify_checkpoints, "ARCHIVE", tmp_path)
    for (name, seed), (path, _) in files.items():
        if seed:
            (tmp_path / path.name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checkpoint hash mismatch"):
        verify_checkpoints.checkpoints()


def test_seed_partition_and_budget():
    args = SimpleNamespace(
        algorithms=["ppo", "sac", "td3", "recurrent-ppo"],
        seeds=[2, 3],
        strategy="residual",
        seconds=4096,
    )
    pairs = pilots.schedule(args)
    assert len(pairs) == len(set(pairs)) == 8
    ids = [{c[2] for c in pilots.cases(p)} for p in ("demo", "validation", "confirm", "test")]
    assert sum(map(len, ids)) == len(set.union(*ids))
    assert min(s for _, s in pairs) > max(set.union(*ids))
    args.seconds = 4097
    with pytest.raises(ValueError):
        pilots.schedule(args)
    args.seconds = 8192
    args.strategy = "autonomous"
    args.algorithms = ["ppo-manager"]
    with pytest.raises(ValueError):
        pilots.schedule(args)


@pytest.mark.parametrize("strategy", dt.STRATEGIES)
def test_views_are_resettable_and_share_training_contract(strategy):
    case = pilots.cases("demo")[0]
    view = dt.FlightView(Day(case), strategy, "ppo", case)
    first, _ = view.reset(seed=case[2])
    assert view.observation_space.contains(first)
    train = dt.Practice("ppo", 400000000, strategy)
    assert train.observation_space == view.observation_space
    assert (view.motor is None) == (strategy != "residual")
    view.step(np.ones(2, np.float32))
    np.testing.assert_array_equal(view.reset(seed=case[2])[0], first)
    if strategy == "autonomous":
        assert not first[:-88].any()
    elif strategy == "cockpit":
        assert not first[:-114].any()
        np.testing.assert_array_equal(first[-7:], dt.context(case))


@torch.inference_mode()
def test_cockpit_package_matches_historical_controls():
    case = pilots.cases("demo")[0]
    active = dt.FlightView(Day(case), case=case)
    original = dt.CockpitPanel(Day(case), "visual")
    obs, _ = original.reset(seed=case[2])
    x, _ = active.reset(seed=case[2])
    model = dt.load_cockpit()
    assert model.observation_space == active.observation_space
    motor = Motor()
    for t in range(10):
        cmd = motor.read(original.frame)
        inputs = dt.inputs(obs, cmd, dt.context(case))
        np.testing.assert_array_equal(x, inputs)
        if t % 4 == 0:
            choice = model.predict(inputs, deterministic=True)[0]
        obs, *_ = original.step(dt.control("balanced", cmd, choice))
        # An off-cadence command must never replace the current adjustment.
        x, *_ = active.step(choice if t % 4 == 0 else np.ones(2, np.float32))
        assert active.unwrapped.state.alt == original.unwrapped.state.alt


def test_reject_wrong_package_contract(monkeypatch, tmp_path):
    record = json.loads((dt.COCKPIT / "run.json").read_text())
    record["contract"]["channels"].reverse()
    (tmp_path / "run.json").write_text(json.dumps(record))
    monkeypatch.setattr(dt, "COCKPIT", tmp_path)
    with pytest.raises(ValueError, match="schema"):
        dt.load_cockpit()


def test_profiles_and_cockpit_sensor_rules(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval_model.py", "--out", "demo"])
    assert eval_model.parse_args().agent == "autonomous"
    sys.argv.extend(["--agent", "cockpit"])
    assert eval_model.evaluation_args(eval_model.parse_args()).instrument_wrapper == dt.FlightView
    sys.argv.extend(["--lift-sensor", "exact"])
    with pytest.raises(SystemExit):
        eval_model.parse_args()


def test_runs_cannot_overwrite_or_escape(monkeypatch, tmp_path):
    monkeypatch.setattr(pilots, "RUNS", tmp_path)
    for name in ("../external", "C:/tmp", ".", ""):
        with pytest.raises(ValueError):
            pilots.run_folder(name)
    pilots.run_folder("first").mkdir()
    with pytest.raises(FileExistsError):
        pilots.run_train(
            SimpleNamespace(
                run="first", strategy="residual", algorithms=["ppo"], seeds=[5], seconds=4096
            )
        )
