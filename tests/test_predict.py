"""Predictive supervision must stay isolated from onboard commands."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from cockpit import NAMES, WIDTH
from predict_data import STAGES, labels, launches
from predict_train import Curriculum, predictions_loss, teacher_targets


def test_disjoint_stages():
    seen = set()
    for k, (_, n) in STAGES.items():
        group = {c[3] for c in launches(k)}
        assert len(group) == n * 12
        assert group.isdisjoint(seen)
        seen.update(group)


def test_energy_labels_and_censoring():
    h = np.arange(200) * 1.5 + 450
    tas = np.full(200, 25.0)
    y = labels(h, tas, np.zeros(200), True)
    np.testing.assert_allclose(y[:80, :3], np.tile([1, 1.5, 1.5], (80, 1)))
    assert np.isnan(y[80:, :3]).all()
    assert np.all(y[:, 3] == 1)
    tas = np.linspace(20, 34, 200)
    y = labels(500 - tas**2 / 19.62, tas, np.zeros(200), False)
    np.testing.assert_allclose(y[:80], 0, atol=1e-6)
    assert np.isnan(labels(h[:60], tas[:60], np.zeros(60), False)[:, :3]).all()


def test_reserve_depends_only_on_path_to_next_point():
    h = np.array([400.0, 410, 350, 299, 320, 330, 340])
    legs = np.array([2, 2, 1, 1, 1, 0, 0])
    y = labels(h, np.full(7, 26.0), legs, False)
    np.testing.assert_array_equal(y[:, 3], [1, 1, 0, 0, 1, 0, 0])
    h[2] = 299  # the waypoint reading counts toward the previous leg
    assert labels(h, np.full(7, 26.0), legs, True)[0, 3] == 0


def test_teacher_contacts_only_eligible_speed():
    x = torch.zeros(7, WIDTH * 8)
    for key in ["started", "air_valid", "setting_valid", "height", "ground", "stf"]:
        x[:, NAMES.index(key) - WIDTH] = 1
    for i, key in enumerate(["started", "air_valid", "setting_valid", "height", "ground"]):
        x[i, NAMES.index(key) - WIDTH] = 0
    x[5, NAMES.index("bank") - WIDTH] = 0.5
    u = torch.full((7, 2), -0.8)
    y, m = teacher_targets(x, u)
    assert m.tolist() == [False] * 6 + [True]
    torch.testing.assert_close(y[:6], u[:6])
    torch.testing.assert_close(y[:, 0], u[:, 0])
    assert y[-1, 1].item() == pytest.approx(0.3)
    assert u[-1, 1].item() == pytest.approx(-0.8)


def test_missing_future_has_no_gradient():
    t = torch.tensor([[float("nan")] * 3 + [1.0]])
    p = torch.zeros((1, 4), requires_grad=True)
    predictions_loss(p, t).backward()
    torch.testing.assert_close(p.grad, torch.tensor([[0.0, 0.0, 0.0, -0.5]]))


@pytest.mark.parametrize("aux", [True, False])
def test_detached_head_never_trains_control_actor(tmp_path, aux):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(78)
        actor = nn.Sequential(nn.Linear(WIDTH, 256), nn.Tanh())
        command = nn.Linear(256, 2)
        model = SimpleNamespace(
            policy=SimpleNamespace(
                mlp_extractor=SimpleNamespace(policy_net=actor), action_net=command
            )
        )
        x = torch.randn(100, WIDTH)
        monitor = Curriculum(
            tmp_path,
            model,
            dict(auxiliary=aux, seed=123),
            x,
            torch.zeros(100, 2),
            torch.ones(100, 4),
        )
        old_actor, old_action, old_head = (
            p.detach().clone() for p in [actor[0].weight, command.weight, monitor.head.weight]
        )
        monitor.refresh()
        assert torch.equal(old_actor, actor[0].weight) != aux
        assert torch.equal(old_action, command.weight)
        assert not torch.equal(old_head, monitor.head.weight)


def test_quiet_cruise_requires_a_continuous_usable_history():
    from predict_acquisition import masks

    frames = torch.zeros(5, 8, WIDTH)
    for name in ("air_valid", "vario_valid", "started"):
        frames[:, :, NAMES.index(name)] = 1
    frames[1, 0, NAMES.index("netto")] = 0.4 / 3
    frames[2, 3, NAMES.index("vario_valid")] = 0
    frames[3, :, NAMES.index("bank")] = -0.5
    frames[4, 1, NAMES.index("started")] = 0
    m = masks(frames.flatten(1))
    assert m["quiet"].tolist() == [True, False, False, False, False]
    assert m["turning"].tolist() == [False, False, False, True, False]


def test_future_information_stops_at_horizon():
    h = np.full(140, 500.0)
    v = np.full(140, 25.0)
    legs = np.zeros(140)
    before = labels(h, v, legs, True)
    h[121:] += 70
    after = labels(h, v, legs, True)
    np.testing.assert_array_equal(before[0], after[0])
    assert before[1, 0] == 0 and after[1, 0] == 1


def test_stage_schedules_have_expected_sizes():
    from predict_eval import plans
    from predict_train import ARMS

    pick = {"representatives": {k: 195110000 for k in ARMS}}
    assert len(plans("validation", None)) == 468
    assert len(plans("test", pick)) == 1560
    assert len(plans("stress", pick)) == 192


def test_closed_loop_override_differs_from_missing():
    from cockpit import Fix, Packet
    from cockpit_stress import override

    fix = Fix(2, None, (Packet("setting", 2, 2, (1.0, 1, 1.0, 0.0)),))
    assert not override(fix, "missing").packets
    assert override(fix, "zero").packets[0].values == (0.0, 0, 1.0, 0.0)
    assert override(fix, "high").packets[0].values == (3.0, 0, 1.0, 0.0)
    assert fix.packets[0].values == (1.0, 1, 1.0, 0.0)
