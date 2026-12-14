"""Build training-only labels from completed flights. Policy inputs are strictly causal."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from cockpit_train import PACKAGE, PARENT, WIDTH, digest, frozen, make_vec, study
from flight_eval import PANELS

OUT = study.ROOT / "experiments/results/predictive"
REPORT = study.ROOT / "docs/predictive"
STAGES = {
    "teach": (191110000, 6),
    "probe": (193110000, 2),
    "validation": (196110000, 3),
    "test": (198110000, 10),
    "stress": (200110000, 1),
}


def launches(stage):
    base, n = STAGES[stage]
    return [
        (sky, family, levels[family], seed, points)
        for j, (sky, (_, levels)) in enumerate(PANELS.items())
        for family, seed, points in study.launches(base + j * 1000000, n, levels)
    ]


def labels(height, tas, legs, finished, horizon=120, span=20):
    """Best future sustained energy gain, usability, net change and next-point reserve."""
    energy = height + tas**2 / 19.62
    n = len(height)
    y = np.full((n, 4), np.nan, np.float32)
    if n > horizon:
        rate = (energy[span:] - energy[:-span]) / span
        best = np.lib.stride_tricks.sliding_window_view(rate, horizon - span + 1).max(1)
        y[:-horizon, 0] = best >= 1.0
        y[:-horizon, 1] = best
        y[:-horizon, 2] = (energy[horizon:] - energy[:-horizon]) / horizon
    # A target change on the next reading counts as reaching the prior waypoint.
    minimum = np.inf
    reached = finished
    for i in reversed(range(n)):
        if i + 1 < n and legs[i] != legs[i + 1]:
            minimum = height[i + 1]
            reached = True
        minimum = min(minimum, height[i])
        y[i, 3] = reached and minimum >= 300
    return y


@lru_cache(maxsize=1)
def parent():
    return frozen(PACKAGE)[0]


@torch.inference_mode()
def record(job):
    stage, (sky, family, level, seed, _) = job
    dest = OUT / stage / f"{seed}.npz"
    if dest.exists():
        return
    env = make_vec("visual", level, sky)
    panel = env.venv.venv.envs[0].env
    try:
        env.seed(seed)
        x = env.reset()
        teacher = parent()
        frames, controls, values = [], [], []
        while True:
            a = panel.frame.panel
            values.append((a.altitude, a.tas, len(panel.frame.nav.legs)))
            old = x.reshape(1, 8, WIDTH)[:, :, :88].copy()
            old[:, :, 63:] = 0
            u = teacher.predict(old.reshape(1, -1), deterministic=True)[0]
            if a.tick % 5 == 0:
                frames.append(x[0].copy())
                controls.append(u[0].copy())
            x, _, done, info = env.step(u)
            if done[0]:
                break
        audit = info[0]["audit"]
        assert len(values) == audit["seconds"] and audit["energy_error"] < 1e-6
        y = labels(*np.array(values).T, audit["outcome"] == "finished")
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            x=np.array(frames),
            u=np.array(controls),
            y=y[::5],
            seconds=len(values),
            outcome=audit["outcome"],
            fingerprint=audit["fingerprint"],
        )
        tmp.replace(dest)
        print(stage, seed, len(frames), flush=True)
    finally:
        env.close()


def combine(stage):
    groups = []
    stats = []
    for sky, family, _, seed, _ in launches(stage):
        with np.load(OUT / stage / f"{seed}.npz") as row:
            x, u, y = row["x"], row["u"], row["y"]
            assert len(x) == len(y) == len(u) and x.shape[1] == 8 * WIDTH
            groups.append((x, u, y, np.full(len(x), seed)))
            stats.append(
                dict(
                    seed=seed,
                    panel=sky,
                    family=family,
                    seconds=int(row["seconds"]),
                    samples=len(y),
                    outcome=str(row["outcome"]),
                    fingerprint=str(row["fingerprint"]),
                )
            )
    archive = OUT / f"{stage}.npz"
    np.savez(
        archive,
        **{
            k: np.concatenate(v)
            for k, v in zip(("x", "u", "y", "seed"), zip(*groups, strict=True), strict=True)
        },
    )
    (OUT / f"{stage}.json").write_text(
        json.dumps(dict(sha256=digest(archive), courses=stats), indent=2)
    )
    print(stage, sum(s["samples"] for s in stats), flush=True)


def main(workers):
    OUT.mkdir(exist_ok=True, parents=True)
    lock = OUT / "data-lock.json"
    inputs = dict(
        parent=PARENT["sha256"],
        sources={
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("predict_data", "cockpit", "cockpit_train", "pilot_panel", "pilot_inputs")
        },
    )
    if lock.exists() and json.loads(lock.read_text()) != inputs:
        raise ValueError("Input mismatch in teaching cache")
    lock.write_text(json.dumps(inputs, indent=2))
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for stage in ("teach", "probe"):
            (OUT / stage).mkdir(exist_ok=True)
            list(pool.map(record, [(stage, c) for c in launches(stage)]))
            combine(stage)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=18)
    main(p.parse_args().workers)
