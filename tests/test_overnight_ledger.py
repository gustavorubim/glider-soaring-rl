import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.report import command_argument  # noqa: E402


def test_replay_command_expands_root_and_preserves_special_path_characters(tmp_path):
    source = tmp_path / "original"
    destination = tmp_path / "new root"
    name = "learner $PARENT's weights"
    argument = command_argument(str(source / name), source)
    run = subprocess.run(
        ["sh", "-c", 'printf "%s" ' + argument],
        env={**os.environ, "RUN": str(destination)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert run.stdout == str(destination / name)
