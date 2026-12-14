"""Verify the retained weights and replay the published eight-pilot check offline."""

import json
import math

from stride_score import BASE, KEYS, ROOT, SEEDS, digest, fly, study, weights

SCORES = ROOT / "docs/altair"
ARCHIVE = ROOT / "models/research"


def checkpoints():
    """Read the original pre-scoring lock, including the shared tactical motor."""
    hashes = json.loads((SCORES / "controls.json").read_text())["models"]
    paths = {(n, 0): weights(n, 0) for n in BASE}
    for name in ("strategic", "mixed"):
        for seed in SEEDS:
            paths[name, seed] = ARCHIVE / f"{name}-{seed}.zip"
    if {f"{n}-{s}" for n, s in paths} != set(hashes):
        raise ValueError("Checkpoint inventory differs from the published controls")
    verified = {}
    for (name, seed), path in paths.items():
        sha = hashes[f"{name}-{seed}"]
        if digest(path) != sha:
            raise ValueError(f"Checkpoint hash mismatch: {path}")
        verified[name, seed] = path, sha
    return verified


def main():
    import pandas as pd

    study.B.one_thread()
    files = checkpoints()
    rows = pd.read_csv(SCORES / "controls.csv", dtype={"day": str})
    cases = rows[rows.panel == "recheck"].to_dict("records")
    if len(cases) != len(files) or {(r["name"], r["train_seed"]) for r in cases} != set(files):
        raise ValueError("Expected one reference flight per checkpoint")
    for case in cases:
        path, sha = files[case["name"], case["train_seed"]]
        result = fly(tuple(case[k] for k in KEYS), path, sha)
        for key in ("fingerprint", "sky", "outcome", "seconds", "safe"):
            if result[key] != case[key]:
                raise ValueError(f"{path.name} changed {key}: {result[key]} vs {case[key]}")
        if not math.isclose(result["min_alt"], case["min_alt"], abs_tol=1e-6):
            raise ValueError(f"Minimum altitude changed for {path}")
        print(path.relative_to(ROOT), result["outcome"], result["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
