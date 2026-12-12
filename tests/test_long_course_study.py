"""Study guards: task-size intervention and pre-reset ending semantics."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from long_course_eval import terminal_outcome  # noqa: E402
from long_course_study import LongMix  # noqa: E402

from soaring_rl.envs.task_generator import build_task  # noqa: E402


def test_long_mix_preserves_sensors_and_produces_both_lengths():
    rng = np.random.default_rng(77)
    rows = [LongMix()(rng) for _ in range(60)]
    km = [build_task(row['turnpoints']).total_distance / 1000 for row in rows]
    assert any(30 <= d <= 150 for d in km)
    assert any(175 <= d <= 300 for d in km)
    assert all(30 <= d <= 150 or 175 <= d <= 300 for d in km)
    assert all(r['lift_sensor'] == 'vario' and r['wind_sensor'] == 'estimate' and r['thermal_drift'] for r in rows)


@pytest.mark.parametrize('state,expected', [
    ((True, False, True, 200, 150), 'finished'),
    ((True, False, True, 149, 150), 'landed_out'),
    ((True, False, False, 149, 150), 'landed_out'),
    ((False, True, False, 150.5, 150), 'timeout'),
])
def test_explicit_terminal_outcomes(state, expected):
    assert terminal_outcome(*state) == expected


def test_pairing_refuses_mismatched_or_duplicate_seeds():
    from long_course_report import pairing

    base = dict(bucket='boss', seed='19', task_km='50', density='1.5',
                reference_wind_mps='.5', radius_m='150')
    assert len(pairing([[base], [dict(base)], [dict(base)]])) == 3
    with pytest.raises(ValueError, match='seed sets'):
        pairing([[base], [dict(base, seed='20')]])
    with pytest.raises(ValueError, match='duplicate'):
        pairing([[base], [base, dict(base)]])
    with pytest.raises(ValueError, match='scenario mismatch'):
        pairing([[base], [dict(base, radius_m='250')]])
