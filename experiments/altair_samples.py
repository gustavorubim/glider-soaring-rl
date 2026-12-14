"""Development-only imitation data for a controlled width comparison."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from cockpit_train import PACKAGE, digest, study
from day_train import FlightView
from day_world import parent
from season_train import ROOT, Sky, draw

DOC = ROOT / "docs/altair"
OUT = ROOT / "experiments/results/altair"
SEEDS = (451000000, 452000000, 453000000)
WIDTHS = dict(small=128, medium=256, large=512)
WARM = ("basic", "polar", "instruments", "integrated")
ARMS = (*WARM, *WIDTHS)
BUDGET = 262144
BLOCK = 16384


@torch.inference_mode()
def sample(i):
    seed = 454000000 + i * 10000
    teacher = parent()
    obs = np.zeros((BLOCK, 704), np.float32)
    done = True
    dates = []
    for tick in range(BLOCK):
        if done:
            j = len(dates)
            wx, p, _, change, _ = draw(seed, j)
            assert p.day.startswith("2023")
            dates.append(p.day)
            view = FlightView(Sky(p, wx, seed + j, change), "autonomous", "ppo")
            view.env.outages = change == "outage"
            state, _ = view.reset(seed=seed + j)
        obs[tick] = state
        action, _ = teacher.predict(state, deterministic=True)
        state, _, term, trunc, _ = view.step(action)
        done = term or trunc
        if done:
            view.close()
    if not done:
        view.close()
    assert np.isfinite(obs).all() and not obs.reshape(-1, 88)[:, 63:].any()
    file = OUT / f"sample-{i}.npy"
    np.save(file, obs)
    return dict(seed=seed, days=dates, count=BLOCK, sha256=digest(file))


def main(workers):
    OUT.mkdir(exist_ok=True, parents=True)
    DOC.mkdir(exist_ok=True, parents=True)
    sources = [
        Path(__file__),
        DOC / "protocol.md",
        PACKAGE / "model.zip",
        ROOT / "docs/season/training-weather.csv",
    ]
    lock = {f.relative_to(ROOT).as_posix(): digest(f) for f in sources}
    assert (
        lock["models/autonomous_pilot/model.zip"]
        == json.loads((PACKAGE / "run.json").read_text())["sha256"]
    )
    meta = DOC / "samples.json"
    if meta.exists():
        old = json.loads(meta.read_text())
        assert lock == old["inputs"] and all(
            r["sha256"] == digest(OUT / f"sample-{i}.npy") for i, r in enumerate(old["blocks"])
        )
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        blocks = list(pool.map(sample, range(4)))
    meta.write_text(json.dumps(dict(inputs=lock, blocks=blocks), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)
