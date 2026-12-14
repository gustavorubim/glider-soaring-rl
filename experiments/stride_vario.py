"""Separate gross and netto probes. Replace the air-mass channel with a causal polar estimate."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from cockpit_train import digest, study
from stride_score import DOC, ROOT, jobs, policy, read, view_for, weights

from soaring_rl.envs.glider_dynamics import GliderDynamics

MODES = ("no_gross", "no_netto", "polar_netto")


def reading(mode, panel, nominal):
    if mode == "no_gross":
        return 0, panel.netto
    if mode == "no_netto":
        return panel.gross, 0
    if mode != "polar_netto":
        raise ValueError(mode)
    # Use only indicated airspeed, bank, height and total energy climb.
    sink = nominal.get_sink_rate(panel.tas, panel.bank, panel.altitude)
    return panel.gross, panel.gross + sink


@torch.inference_mode()
def probe(item):
    job, mode, sha = item
    _, day, seed, change, km, n, s = job
    model, strategy, arm = policy(n, s, weights(n, s), sha)
    view = view_for(day, seed, change, km, n, strategy, arm)
    nominal = GliderDynamics()
    audit = study.AuditedFlight(view, zero_reward=True)
    obs, _ = audit.reset(seed=seed)
    history = np.zeros((8, 2), dtype=np.float32)
    while True:
        panel = view.env.frame.panel
        gross, netto = reading(mode, panel, nominal)
        history[:-1] = history[1:].copy()
        history[-1] = gross / 3, netto / 3
        obs = obs.copy()
        obs.reshape(8, 88)[:, 5:7] = history.clip(-10, 10)
        assert (obs.reshape(8, 88)[:, 63:] == 0).all()
        if mode != "polar_netto":
            assert (obs.reshape(8, 88)[:, 5 if mode == "no_gross" else 6] == 0).all()
        act, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = audit.step(act)
        if term or trunc:
            break
    r = info["audit"]
    audit.close()
    assert r["energy_error"] < 1e-6
    return dict(name=mode, day=day, seed=seed, finish=int(r["outcome"] == "finished"), **r)


def run(workers):
    lock = json.loads((DOC / "probe.json").read_text())
    sha = lock["models/autonomous_pilot/model.zip"]
    for f in (Path(__file__), ROOT / "soaring_rl/envs/glider_dynamics.py", DOC / "probe.csv"):
        lock[f.relative_to(ROOT).as_posix()] = digest(f)
    target = DOC / "vario.json"
    if target.exists() and json.loads(target.read_text()) != lock:
        raise ValueError("Probe inputs changed")
    target.write_text(json.dumps(lock, indent=2) + "\n")
    ref = read("reference").query("panel=='primary' and name=='autonomous'").set_index("seed")
    tasks = [
        (j, m, sha)
        for j in jobs("reference")
        if j[0] == "primary" and j[-2] == "autonomous"
        for m in MODES
    ]
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        df = pd.DataFrame(pool.map(probe, tasks))
    assert len(df) == 246 and (df.groupby("seed").size() == 3).all()
    assert df.fingerprint.eq(df.seed.map(ref.fingerprint)).all()
    df.to_csv(DOC / "vario.csv", index=False)
    print(df.groupby("name")[["finish", "safe"]].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
