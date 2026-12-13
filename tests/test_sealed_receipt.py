import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.qualify import checked_chunk  # noqa: E402


def test_sealed_chunk_requires_the_declared_scorer_controller_model_and_physical_rows(tmp_path):
    engine = tmp_path / "engine"
    csv = tmp_path / "pilot.csv"
    cand = dict(model="pilot.zip", config="config.json", sha256="modelhash")
    identity = dict(offset=0, count=2, condition="ordinary", engine=str(engine))
    rows = [
        dict(condition="ordinary", seed="12", outcome="finished"),
        dict(condition="ordinary", seed="13", outcome="landed_out"),
    ]
    receipt = dict(model="modelhash", episodes=2, panel="general", finished=1)
    cmd = [
        "python",
        str(engine / "experiments/overnight/bench.py"),
        "--mode",
        "route",
        "--model",
        "pilot.zip",
        "--config",
        "config.json",
        "--panel",
        "general",
        "--condition",
        "ordinary",
        "--offset",
        "0",
        "--count",
        "2",
        "--out",
        str(csv),
    ]

    def check(command=cmd, record=receipt, flights=rows):
        checked_chunk(command, record, identity, csv, cand, "general", engine, flights, [12, 13])

    check()
    with pytest.raises(ValueError):
        check(command=[v if v != "route" else "off" for v in cmd])
    with pytest.raises(ValueError):
        check(command=cmd + ["--neutral"])
    with pytest.raises(ValueError):
        check(record=dict(receipt, finished=2))
    with pytest.raises(ValueError):
        check(flights=[rows[0], dict(rows[1], seed="14")])
