"""Separation, replay choice and deterministic trace rendering for full pilot qualification."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from autonomous_replays import Scene, Weather, choose, timeline
from full_pilot_bench import GALLERY, starts
from pilot_learning_curve import first_cases


def test_separate_courses_and_unique_cache_keys():
    seen = set()
    for stage, n in (("select", 36), ("test", 120), ("gallery", 270), ("sweep", 2338)):
        work = starts(stage)
        assert len(work) == n
        assert len({(panel, sky, seed) for panel, _, _, sky, seed in work}) == n
        seeds = {c[-1] for c in work}
        assert seen.isdisjoint(seeds)
        seen.update(seeds)
    assert set(first_cases()) <= set(starts("select")) and len(first_cases()) == 12
    assert len(GALLERY) == 9 and len(set(c[0] for c in GALLERY)) == 9


def test_replay_prefers_typical_finish_and_labels_failed_bucket():
    rows = pd.DataFrame(
        dict(
            seed=[4, 3, 2, 1],
            seconds=[10, 30, 5, 45],
            outcome=["finished", "finished", "landed_out", "timeout"],
        )
    )
    assert choose(rows).seed == 3
    assert choose(rows.iloc[2:]).seed == 1


def test_slow_turn_includes_every_second_and_both_endpoints():
    t = np.arange(1700)
    track = np.zeros((len(t), 7))
    track[:, 3] = np.clip(t - 300, 0, 48)
    heading = np.clip(t - 300, 0, 48) * 0.21
    frames, window = timeline(track, heading)
    assert window == (300, 348)
    assert frames[0] == 0 and frames[-1] == 1699 and np.all(np.diff(frames) > 0)
    assert set(range(300, 349)) <= set(frames)
    assert timeline(track, t * 0)[1] is None


def test_render_endpoints(tmp_path):
    sky = Weather()
    sky.xy = np.array([[120.0, 250.0]])
    sky.radius = np.array([90.0])
    sky.mean = np.array([2.3])
    sky.phase = sky.freq = np.array([0.0])
    sky.period = None
    sky.state = [(0.0, 0.0, 0.0)] * 4
    sky.density = 1
    trace = np.array([[i, 0.0, i * 25.0, 900.0 - i, 25.0, 0.0, -0.7] for i in range(4)])
    wp = np.array([[0, 0, 150], [1000, 1000, 200], [0, 0, 150]])
    audit = dict(km=2.8, outcome="landed_out")
    scene = Scene(trace, wp, audit, sky, "Test")
    file = tmp_path / "flight.gif"
    scene.save(file)
    with Image.open(file) as img:
        assert img.n_frames == 4 and img.info["loop"] == 0
        first = np.asarray(img.convert("RGB"))
        img.seek(3)
        assert not np.array_equal(first, np.asarray(img.convert("RGB")))
