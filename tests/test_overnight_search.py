import json
import sys
from pathlib import Path

import numpy as np
import pytest

from soaring_rl.envs import SoaringEnv
from soaring_rl.envs.reflection import permutation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.outcome_search import basis  # noqa: E402
from overnight.replay import TrainingReplay  # noqa: E402


def test_head_search_bank_directions_reflect_but_speed_directions_are_invariant():
    rng = np.random.default_rng(64)
    x = rng.uniform(-1, 1, size=(20, 71)).astype(np.float32)
    commands = rng.uniform(-1, 1, size=(20, 2))
    idx, sign = permutation(71)
    original = basis(x, commands)
    reflected = basis(x[:, idx] * sign, commands * np.array([-1, 1]))
    np.testing.assert_allclose(reflected, original * np.array([-1] * 4 + [1] * 4))


def test_replay_bank_rejects_test_seed_even_if_it_has_a_training_label(tmp_path):
    path = tmp_path / "bank.json"
    path.write_text(
        json.dumps(
            dict(
                level="night:departure",
                profile="mixed",
                scenarios=[dict(seed=39000, weight=1, fingerprint="not-a-training-rescue")],
            )
        )
    )
    with pytest.raises(ValueError, match="demonstration namespace"):
        TrainingReplay(SoaringEnv(), path, 0.25, "night:departure", "mixed")
