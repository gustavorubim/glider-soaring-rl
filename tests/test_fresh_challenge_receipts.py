import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight import fresh_challenges  # noqa: E402
from overnight.lab import digest  # noqa: E402


def test_result_hash_cannot_substitute_a_different_fresh_course(tmp_path, monkeypatch):
    monkeypatch.setattr(fresh_challenges, "verified_checkout", lambda root, name: tmp_path)
    monkeypatch.setattr(fresh_challenges, "cases", lambda panel: [("ordinary", "level", "sky", 1)])
    (tmp_path / "locked.json").write_text('{"utc":"2026-12-13T09:54:45+00:00"}')
    (tmp_path / "events.jsonl").write_text("")
    (tmp_path / "challenges").mkdir()
    (tmp_path / "challenges/000.json").write_text('{"scores":{"pilot":{}}}')
    folder = tmp_path / "bench/screen-20000000"
    folder.mkdir(parents=True)
    path = folder / "pilot.csv"
    path.write_text("condition,seed\nordinary,20000002\n")
    ident = dict(
        model="m",
        config="c",
        engine=str(tmp_path),
        panel="screen",
        shift=20000000,
        neutral=False,
        condition=None,
        offset=0,
        count=None,
    )
    path.with_suffix(".json").write_text(
        json.dumps(dict(identity=ident, result_sha256=digest(path), episodes=1))
    )
    c = dict(name="pilot", sha256="m", config_sha256="c")
    with pytest.raises(ValueError, match="wrong fresh challenge start"):
        fresh_challenges.verified_flights(tmp_path, [c], 1)
