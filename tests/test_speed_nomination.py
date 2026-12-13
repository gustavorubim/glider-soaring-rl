import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.speed_alternative import nominate  # noqa: E402


def test_freezes_only_an_improvement_in_speed_safety_and_completion(tmp_path):
    ref = dict(finished=30, safe=25, landouts=10, low_s=100, cost=0.8)
    delta = dict(common=25, elapsed_ratio=0.97, circle_minutes_delta=-1)
    candidate = dict(
        finished=32, safe=27, landouts=8, low_s=99, cost=0.75, vs_cap=delta, vs_warm=delta
    )
    st = dict(
        rank=dict(
            cap=ref,
            warm=ref,
            fast=candidate,
            slow=dict(candidate, finished=34, vs_cap=dict(delta, elapsed_ratio=1.01)),
        ),
        registry=dict(fast=dict(name="fast", sha256="f"), slow=dict(name="slow", sha256="s")),
    )
    rec = nominate(tmp_path, st)
    assert rec["candidate"]["name"] == "fast" and rec["eligible_names"] == ["fast"]
    (tmp_path / "locked.json").write_text(json.dumps({"changed": True}))
    st["rank"]["new"] = dict(candidate, finished=39)
    assert nominate(tmp_path, st) == rec
