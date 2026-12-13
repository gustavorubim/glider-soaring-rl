import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.campaign import publish_lock  # noqa: E402


def test_checkpointed_nomination_can_publish_safely_after_restart(tmp_path):
    locked = dict(
        candidate={"name": "glider", "sha256": "fixed"},
        eligible=True,
        utc="2026-12-13T09:54:45.1+00:00",
    )
    # A previous process already persisted state and the lock but exited before logging.
    (tmp_path / "locked.json").write_text(json.dumps(locked))
    publish_lock(tmp_path, locked)
    publish_lock(tmp_path, locked)
    records = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["locked_utc"] == locked["utc"]
    assert records[0]["candidate"] == locked["candidate"]
    assert records[0]["status"] == "candidate_locked"
    with pytest.raises(ValueError, match="conflicts"):
        publish_lock(tmp_path, {**locked, "candidate": {"name": "replacement"}})


def test_preexisting_state_can_recreate_missing_lock_file(tmp_path):
    lock = dict(candidate={"name": "glider"}, eligible=False, utc="timestamp")
    publish_lock(tmp_path, lock)
    assert json.loads((tmp_path / "locked.json").read_text()) == lock
