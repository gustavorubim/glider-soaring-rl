import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight import exact_replication  # noqa: E402
from overnight.replicate import replicate  # noqa: E402


def test_replication_preserves_original_flags_and_schedule_before_publishing(tmp_path, monkeypatch):
    parent = tmp_path / "parent.zip"
    parent.write_bytes(b"parent")
    src = tmp_path / "source"
    src.mkdir()
    cfg = {
        "name": "selected",
        "seed": 7,
        "commit": "abc",
        "init_model": str(parent),
        "timesteps": 500000,
        "mission_objective": "potential",
        "mission_clearance_weight": 0.70,
        "fresh_critic": True,
        "critic_warmup": 1,
    }
    config = tmp_path / "selected.json"
    config.write_text(json.dumps(cfg))
    command = [
        sys.executable,
        "-u",
        "experiments/run.py",
        "--name",
        "selected",
        "--seed",
        "7",
        "--timesteps",
        "500000",
        "--mission-objective",
        "potential",
        "--mission-clearance-weight",
        ".70",
        "--fresh-critic",
        "--critic-warmup",
        "1",
    ]
    (tmp_path / "events.jsonl").write_text(
        json.dumps(dict(status="started", job="selected-7", command=command)) + "\n"
    )
    monkeypatch.setattr(exact_replication, "source_for", lambda root, settings: src)
    scored = []

    def train(root, job, args, cwd, pass_fds=()):
        assert args[: len(command)] == command and cwd == src
        assert len(pass_fds) == 1
        seed = int(args[-5])
        name = args[-3]
        saved = tmp_path / "trials" / name / f"seed{seed}"
        (saved / "ckpt").mkdir(parents=True)
        (saved / "ckpt/model_125000.zip").write_bytes(str(seed).encode())
        (saved / "config.json").write_text(json.dumps({**cfg, "name": name, "seed": seed}))
        (saved / "summary.json").write_text("{}")

    def check(root, engine, c, panel):
        assert not (root / "replications.json").exists()
        assert panel == "rank"
        scored.append(c["name"])

    monkeypatch.setattr(exact_replication, "execute", train)
    monkeypatch.setattr(exact_replication, "score", check)
    result = replicate(
        tmp_path, src, dict(model=str(tmp_path / "model_125000.zip"), config=str(config)), jobs=1
    )
    assert (
        [v["name"] for v in result]
        == scored
        == ["exact_locked_replication.s18001.k125000", "exact_locked_replication.s18002.k125000"]
    )
    assert json.loads((tmp_path / "replications.json").read_text()) == result
