import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.channel_transfer import ridge_adjustment  # noqa: E402


def test_channel_projection_recovers_a_known_adjustment_and_intercept():
    rng = np.random.default_rng(32)
    x = rng.normal(size=(300, 3))
    target = x @ np.array([0.5, 1.0, -0.2]) + 0.7
    d, b = ridge_adjustment(x, target, 1e-8)
    np.testing.assert_allclose(d, [0.5, 1.0, -0.2], atol=1e-6)
    assert b == pytest.approx(0.7, abs=1e-6)


def test_channel_projection_rejects_nonfinite_examples():
    with pytest.raises(ValueError, match="non-finite"):
        ridge_adjustment([[1.0], [np.nan]], [0.0, 1.0], 0.01)


def test_channel_training_entrypoint_imports_from_outside_the_checkout(tmp_path):
    script = Path(__file__).resolve().parents[1] / "experiments/overnight/channel_transfer.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--recipient" in result.stdout and "--validation-data" in result.stdout
