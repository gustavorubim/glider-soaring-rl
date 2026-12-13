"""Rebuild missing Route traces from the committed energy study's course lists."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import roll_study as study
from fc_choice import OUT, PANELS, REPORT, SOURCES, Planner
from flight_train import digest


def source(job):
    split, r = job
    path = OUT.parent / "energy" / split
    path.mkdir(parents=True, exist_ok=True)
    file = path / f"{r['seed']}-completion-route.npz"
    if not file.exists():
        study.flight(
            (r["family"], r["seed"], r["n_points"] - 2, "completion", "route", path, False),
            Planner,
            r["panel"],
            PANELS[r["panel"]][1],
        )
    with np.load(file) as z:
        row = json.loads(str(z["row"]))
        for key in ("seed", "family", "seconds", "fingerprint", "outcome", "safe"):
            assert r[key] == row[key], (file, key)
        assert len(z["planning"]) == len(z["trace"]) == row["seconds"]
    return row["seed"]


def jobs():
    for split in SOURCES:
        df = pd.read_csv(REPORT.parent / "energy" / split.split("/")[-1] / "flights.csv")
        for r in df[df.arm == "route"].to_dict("records"):
            yield split, r


def manifest():
    m = study.manifest()
    for key in ("sky", "levels", "arms", "agents", "starts"):
        m.pop(key)
    for p in sorted((study.ROOT / "experiments").glob("*.py")):
        if p.name.startswith("fc_") or p.stem in (
            "flight_eval",
            "flight_drills",
            "flight_train",
            "flight_assist",
            "lift_tracker",
            "phase_drills",
            "phase_bank",
            "energy_control",
            "flight_confirm",
            "roll_analysis",
        ):
            m["hashes"][p.relative_to(study.ROOT).as_posix()] = digest(p)
    m["hashes"]["experiments/fc_explorer.html"] = digest(
        study.ROOT / "experiments/fc_explorer.html"
    )
    m["policy"] = "completion with route"
    m["panels"] = {k: v[1] for k, v in PANELS.items()}
    m["archive"] = list(SOURCES)
    m["qualification"] = "See protocol.md. Follow-up uses the same two 60-course panels."
    (REPORT / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")


if __name__ == "__main__":
    work = list(jobs())
    assert len(work) == 444
    if all(
        (OUT.parent / "energy" / split / f"{r['seed']}-completion-route.npz").exists()
        for split, r in work
    ):
        results = list(map(source, work))
    else:
        with ProcessPoolExecutor(max_workers=16, initializer=study.B.one_thread) as pool:
            results = list(pool.map(source, work))
    assert len(set(results)) == len(work)
    print(len(results), "matched archived Route flights")
    manifest()
