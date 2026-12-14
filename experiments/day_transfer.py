"""Separate robustness check on the existing changing and shifted weather generators."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from cockpit_train import digest
from day_extensions import Evolving
from day_train import METHODS, SEEDS, context, control, inputs, load, period
from day_world import OUT, REPORT, CockpitPanel, Motor, PilotPanel, offers, study

from soaring_rl.envs.night_scenarios import NIGHT_LEVELS
from soaring_rl.envs.soaring_env import SoaringEnv

FAMILIES = ("ordinary", "sparse", "wind", "combined", "long", "many")


def representatives(validation):
    result = {"auto": 0}
    for arm in METHODS:
        rows = validation[validation.arm == arm]
        assert set(rows.train_seed) == set(SEEDS) and len(rows) == 48
        g = rows.groupby("train_seed")[["finish", "safe", "score_time"]].sum()
        result[arm] = int(
            g.sort_values(["finish", "safe", "score_time"], ascending=[False, False, True]).index[1]
        )
    return result


@torch.inference_mode()
def simulate(job):
    sky, family, seed, arm, s = job
    if sky == "compact":
        case = next(c for c in offers("test") if c[2:] == (seed, 18, 60))
        e = Evolving(case, sky)
    else:
        e = SoaringEnv(task_sampler=NIGHT_LEVELS[family], sky_profile=sky, energy_exchange=True)
    p = PilotPanel(e, groups=()) if arm == "auto" else CockpitPanel(e, "visual")
    audit = study.AuditedFlight(p, zero_reward=True)
    obs, _ = audit.reset(seed=seed)
    motor = Motor()
    if arm != "auto":
        policy = load(arm, s)
        # The legacy panel has no forecast. Impute only development means,
        # then insert the actual declared distance and deadline.
        ctx = np.mean([context(c) for c in offers("development")], axis=0)
        ctx[5:] = p.frame.nav.total / 60000, p.frame.nav.deadline / 10800
        if sky == "compact":
            ctx = context(case)
        state = None
    while True:
        cmd = motor.read(p.frame)
        if arm != "auto":
            if p.frame.panel.tick % period(arm) == 0:
                choice, state = policy.predict(
                    inputs(obs, cmd, ctx), state=state, deterministic=True
                )
            cmd = control(arm, cmd, choice)
        obs, _, term, trunc, info = audit.step(cmd)
        if term or trunc:
            break
    audit.close()
    r = info["audit"]
    assert r["energy_error"] < 1e-6
    return dict(
        condition=sky + "-" + family,
        seed=seed,
        arm=arm,
        train_seed=s,
        finish=int(r["outcome"] == "finished"),
        **r,
    )


def run(workers):
    pick = representatives(pd.read_csv(REPORT / "validation.csv"))
    lock = json.loads((REPORT / "validation.json").read_text())
    for arm, s in pick.items():
        if arm != "auto":
            file = OUT / f"{arm}-{s}.zip"
            assert digest(file) == lock[file.relative_to(study.ROOT).as_posix()]
    (REPORT / "representatives.json").write_text(json.dumps(pick, indent=2) + "\n")
    jobs = [
        (sky, family, 341000000 + 10000 * i + 100 * j + k, a, s)
        for i, sky in enumerate(("changing", "shifted"))
        for j, family in enumerate(FAMILIES)
        for k in range(4)
        for a, s in pick.items()
    ]
    jobs.extend(
        ("compact", "60", c[2], a, s)
        for c in offers("test")
        if c[3:] == (18, 60)
        for a, s in pick.items()
    )
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        rows = []
        for r in pool.map(simulate, jobs):
            rows.append(r)
            if len(rows) % 60 == 0:
                print(len(rows), flush=True)
                pd.DataFrame(rows).to_csv(OUT / "transfer.csv", index=False)
    df = pd.DataFrame(rows)
    assert df.groupby("seed").fingerprint.nunique().eq(1).all()
    df.to_csv(REPORT / "transfer.csv", index=False)
    print(df.groupby([df.condition.str.split("-").str[0], "arm"])[["finish", "safe"]].sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    run(p.parse_args().workers)
