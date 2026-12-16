"""Rebuild the exact historical simulator in the ignored results tree for mode audits."""

import hashlib
import json
import subprocess
from pathlib import Path

import soaring_rl


def run():
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / "docs/world/robustness/freeze.json").read_text())
    dest = root / "experiments/results/world/frontier/history"
    for name, sha in lock["files"].items():
        if not name.startswith("soaring_rl/world/"):
            continue
        data = subprocess.check_output(["git", "show", "442aaed:" + name], cwd=root)
        if hashlib.sha256(data).hexdigest() != sha:
            data = data.replace(b"\n", b"\r\n")
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(name)
        out = dest / name
        out.parent.mkdir(exist_ok=True, parents=True)
        if not out.exists() or out.read_bytes() != data:
            out.write_bytes(data)
    soaring_rl.__path__.insert(0, str(dest / "soaring_rl"))
    from soaring_rl.world import fleet, hrrr, lift

    if dest not in Path(fleet.__file__).parents:
        raise RuntimeError("Historical sources must be loaded in a fresh process")
    fleet.ROOT = hrrr.ROOT = root
    hrrr.OUT = root / "data/world"
    lift.MODEL = root / "models/world/lift.pt"
    from world_frontier_divergence import main

    main()


if __name__ == "__main__":
    run()
