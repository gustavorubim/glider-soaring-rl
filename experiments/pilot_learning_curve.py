"""Diagnostic snapshots only. Selection uses the 36 full-budget validation starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import pandas as pd
from autonomous import PPO, spec
from full_pilot_bench import ARMS, REPORT, ROOT, SEED, digest, make_vec, starts, study

SNAPSHOTS = (262144, 524288, 1048576)


@lru_cache
def snapshot(arm, step):
    path = ROOT / arm / f"step-{step}.zip"
    return PPO.load(path, device="cpu"), digest(path), spec(ARMS[arm][0], SEED, step, True, False)


def score(job):
    arm, step, case = job
    panel, condition, level, sky, seed = case
    model, key, config = snapshot(arm, step)
    vec = make_vec(config, level, sky)
    try:
        vec.seed(seed)
        obs = vec.reset()
        while True:
            act = model.predict(obs, deterministic=True)[0]
            obs, _, done, (info,) = vec.step(act)
            if done[0]:
                return dict(
                    agent=arm,
                    steps=step,
                    model_sha256=key,
                    panel=panel,
                    condition=condition,
                    seed=seed,
                    **info["audit"],
                )
    finally:
        vec.close()


def first_cases():
    selected = {}
    for c in starts("select"):
        selected.setdefault(c[:2], c)
    return list(selected.values())


def collect():
    early = [pd.read_csv(ROOT / f"curve-{step}.csv") for step in SNAPSHOTS]
    final = pd.read_csv(REPORT / "select.csv")
    final = final[final.seed.isin([c[-1] for c in first_cases()])].copy()
    from full_pilot_train import STEPS

    final["steps"] = STEPS
    hashes = {a: digest(ROOT / a / "model.zip") for a in ARMS}
    final["model_sha256"] = final.agent.map(hashes)
    df = pd.concat([*early, final], ignore_index=True)
    assert len(df) == 192 and df.groupby("seed").fingerprint.nunique().max() == 1
    cases = final.drop_duplicates("seed").set_index("seed")
    for field in ("level", "sky"):
        df[field] = df.seed.map(cases[field])
        assert df[field].notna().all()
    df["finish"] = (df.outcome == "finished").astype(int)
    df.to_csv(REPORT / "learning.csv", index=False)
    print(df.groupby(["agent", "steps"])[["finish", "safe", "score_time"]].mean().round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, choices=SNAPSHOTS)
    args = parser.parse_args()
    if args.step:
        jobs = [(a, args.step, c) for c in first_cases() for a in ARMS]
        with ProcessPoolExecutor(max_workers=4, initializer=study.B.one_thread) as pool:
            data = pd.DataFrame(pool.map(score, jobs))
        data.to_csv(ROOT / f"curve-{args.step}.csv", index=False)
        print(data.groupby(["agent", "outcome"]).size())
    else:
        collect()
