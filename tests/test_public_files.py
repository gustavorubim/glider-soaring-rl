"""This repository is public, so no tracked file may carry a path from someone's own computer."""

import io
import re
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOME = re.compile(rb"(?i)[a-z]:[\\/]+users[\\/]+\w|/Users/\w+/|/home/\w+/|onedrive[\\/]")


def leaks(data):
    """Home-folder paths in a file, looking inside zips, which is how checkpoints are stored."""
    low = data.lower()
    found = []
    if any(word in low for word in (b"users", b"/home/", b"onedrive")):  # much faster than the pattern alone
        found = [m.group() for m in HOME.finditer(data)]
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in z.namelist():
                found += leaks(z.read(name))
    return found


def test_finds_paths_in_text_and_checkpoints():
    path = "C:" + r"\Users\someone\glider\wide.pt"
    box = io.BytesIO()
    with zipfile.ZipFile(box, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data.pkl", path * 50)
    for data in (path.encode(), path.replace("\\", "/").encode(), path.replace("\\", "\\\\").encode(), box.getvalue()):
        assert leaks(data)
    assert not leaks(b"models/world/wide.pt https://example.org/users/guide")


def test_no_tracked_file_shows_a_home_folder():
    try:
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("Needs a git checkout")
    files = [ROOT / p for p in listed.decode().split("\0") if p]
    files = [p for p in files if p.is_file() and p != Path(__file__).resolve()]
    assert len(files) > 100
    bad = [p.relative_to(ROOT).as_posix() for p in files if leaks(p.read_bytes())]
    assert bad == []
