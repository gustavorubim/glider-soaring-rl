"""Re-simulate recorded requests through the controllers, physics, guidance and audit."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import roll_study as study
from energy_control import ARMS, EXTRA, Planner
from energy_study import OUT, REPORT, Combined, file_for, protocol

VERIFIED = OUT / "verified"
LOGGER = "experiments/roll_study.py"
# Original simulation snapshot 88af9d9 and the terminal metadata capture correction.
BEFORE = "0a3dc8aa81feafdb85efb17a51e8b5d8fbfe8cbd8d05b0d33c12453b973a4c9c"
AFTER = "7630c9c73921d0cd259e64846da67116bc95be9f557f2621a4d8097918f50edb"


def inputs():
    original = json.loads((OUT / "manifest.json").read_text())
    assert original == json.loads((REPORT / "manifest.json").read_text())
    current = protocol()
    if original["hashes"][LOGGER] == BEFORE and current["hashes"][LOGGER] == AFTER:
        current["hashes"][LOGGER] = BEFORE
    assert current == original
    return original


class Recorded:
    def __init__(self, z):
        f = list(z["fields"])
        a = z["trace"][:, [f.index("requested_bank"), f.index("requested_speed")]]
        self.commands = ((a - [0, 24]) / [60, 10]).astype(np.float32)
        self.i = 0

    def predict(self, obs, deterministic):
        self.i += 1
        return self.commands[self.i - 1 : self.i], None

    def load(self, name):
        _, path, mode = study.profile(name)
        return self, json.loads(path.read_text()), mode


def replay(stage, panel, levels, family, seed, n, arm):
    src = file_for(stage, seed, arm)
    dest = VERIFIED / stage
    target = dest / src.name
    with np.load(src) as original:
        if not target.exists():
            rec = Recorded(original)
            job = (family, seed, n, "completion", arm, dest, False)
            study.flight(job, Combined if arm == "hybrid" else Planner, panel, levels, rec.load)
            assert rec.i == len(rec.commands)
        with np.load(target) as check:
            for k in original.files:
                if k == "planning" and original[k].size == 0:
                    continue
                assert np.array_equal(original[k], check[k]), (src, k)
            if arm != "hybrid":
                assert check["planning"].shape == (len(check["trace"]), len(EXTRA))
    return seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["development", "confirmation", "all"], default="all")
    parser.add_argument("--jobs", type=int, default=22)
    args = parser.parse_args()
    m = inputs()
    current = protocol()
    VERIFIED.mkdir(exist_ok=True)
    manifest = VERIFIED / "manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == current
    manifest.write_text(json.dumps(current, indent=2))
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=study.B.one_thread) as pool:
        for stage, plans in m["sets"].items():
            if args.stage not in ("all", stage):
                continue
            (VERIFIED / stage).mkdir(exist_ok=True)
            work = [
                pool.submit(replay, stage, panel, plan["levels"], family, seed, n, arm)
                for panel, plan in plans.items()
                for family, seed, n in plan["starts"]
                for arm in ARMS
            ]
            for i, f in enumerate(as_completed(work), 1):
                f.result()
                if i % 100 == 0 or i == 1:
                    print(stage, i, len(work), "matched", flush=True)
            (REPORT / f"{stage}-replay.json").write_text(
                json.dumps(
                    dict(
                        stage=stage,
                        matched=len(work),
                        simulation_logger=m["hashes"][LOGGER],
                        replay_logger=current["hashes"][LOGGER],
                    ),
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
