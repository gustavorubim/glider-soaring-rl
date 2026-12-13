import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.response_training_eval import (  # noqa: E402
    LOCKED_SHIFT,
    check_flights,
    locked_responses,
)


def test_response_twins_require_the_frozen_model_and_configuration(tmp_path):
    model, cfg = tmp_path / "model.zip", tmp_path / "config.json"
    model.write_bytes(b"test weights")
    cfg.write_text("{}")
    with pytest.raises(ValueError, match="frozen candidate"):
        locked_responses(tmp_path, model, cfg)
    c = dict(
        sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(),
    )
    lock = dict(candidate=c)
    for name, content in (
        ("locked", lock),
        ("speed-nomination", lock),
        ("state", dict(locked=lock, registry=dict(cap=c, warm=c))),
    ):
        (tmp_path / (name + ".json")).write_text(json.dumps(content))
    assert locked_responses(tmp_path, model, cfg) == (
        ("reference", LOCKED_SHIFT, False),
        ("energy_exchange", LOCKED_SHIFT, True),
    )
    cfg.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="weights and config"):
        locked_responses(tmp_path, model, cfg)


def test_reference_and_coupled_rows_require_the_corresponding_energy_audit():
    row = dict(seed=1, changing=0, energy_error=None)
    check_flights([row], [1], False)
    with pytest.raises(ValueError, match="physically inconsistent"):
        check_flights([row], [1], True)
    row["energy_error"] = 1e-12
    check_flights([row], [1], True)
    with pytest.raises(ValueError, match="physically inconsistent"):
        check_flights([row], [1], False)
