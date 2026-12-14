"""Post-study observation sensitivity. Reuse primary scenarios without changing flight physics."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
from cockpit_train import digest, study
from stride_score import DOC, ROOT, jobs, policy, read, view_for, weights

MASKS = ("no_clouds", "no_varios", "last_only")


def mask(obs, mode, tick):
    frames = obs.copy().reshape(8, 88)
    if mode == "no_clouds":
        frames[:, 14:63] = 0
    elif mode == "no_varios":
        frames[:, 5:7] = 0
    elif mode == "last_only":
        frames[-min(tick + 1, 8) :] = frames[-1].copy()
    else:
        raise ValueError(mode)
    return frames.ravel()


@torch.inference_mode()
def probe(item):
    job, mode, sha = item
    _, d, seed, change, km, n, s = job
    model, strategy, arm = policy(n, s, weights(n, s), sha)
    view = view_for(d, seed, change, km, n, strategy, arm)
    audit = study.AuditedFlight(view, zero_reward=True)
    obs, _ = audit.reset(seed=seed)
    while True:
        assert not obs.reshape(8, 88)[:, 63:].any()
        act, _ = model.predict(mask(obs, mode, view.unwrapped.step_count), deterministic=True)
        obs, _, term, trunc, info = audit.step(act)
        if term or trunc:
            break
    r = info["audit"]
    audit.close()
    assert r["energy_error"] < 1e-6
    return dict(name=mode, seed=seed, day=d, finish=int(r["outcome"] == "finished"), **r)


def run(workers):
    sha = json.loads((DOC / "reference.json").read_text())["models"]["autonomous-0"]
    inputs = [
        Path(__file__),
        DOC / "reference.csv",
        DOC / "reference.json",
        ROOT / "experiments/stride_score.py",
        ROOT / "experiments/pilot_panel.py",
        ROOT / "experiments/pilot_inputs.py",
    ]
    lock = {f.relative_to(ROOT).as_posix(): digest(f) for f in inputs}
    lock["models/autonomous_pilot/model.zip"] = sha
    target = DOC / "probe.json"
    if target.exists() and json.loads(target.read_text()) != lock:
        raise ValueError("Probe inputs changed")
    target.write_text(json.dumps(lock, indent=2) + "\n")
    ref = read("reference").query("panel=='primary' and name=='autonomous'").set_index("seed")
    tasks = [
        (j, m, sha)
        for j in jobs("reference")
        if j[0] == "primary" and j[-2] == "autonomous"
        for m in MASKS
    ]
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        df = pd.DataFrame(pool.map(probe, tasks))
    assert len(df) == 246 and (df.groupby("seed").size() == 3).all()
    assert df.fingerprint.eq(df.seed.map(ref.fingerprint)).all()
    df.to_csv(DOC / "probe.csv", index=False)
    print(df.groupby("name")[["finish", "safe"]].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
