"""Verify replay class restoration and rerun every affected scored flight."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from day_eval import jobs
from day_train import Balanced, load
from day_world import REPORT, fly, study


def checked(job):
    _, a, s = job
    assert isinstance(load(a, s).replay_buffer, Balanced)
    return fly(job)


def run(workers):
    keys = ["arm", "train_seed", "condition", "seed"]
    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for stage in ("validation", "test"):
            subset = [job for job in jobs(stage) if job[1] in ("balanced", "both")]
            ref = pd.read_csv(REPORT / (stage + ".csv"))
            ref = ref[ref.arm.isin(["balanced", "both"])].set_index(keys).sort_index()
            new = pd.DataFrame(pool.map(checked, subset)).set_index(keys).sort_index()
            pd.testing.assert_frame_equal(new, ref, check_exact=False, rtol=1e-12, atol=1e-12)
            results.append(
                dict(
                    stage=stage,
                    reproduced=len(new),
                    max_time_error=np.max(abs(new.seconds - ref.seconds)),
                )
            )
            print(results[-1], flush=True)
    pd.DataFrame(results).to_csv(REPORT / "recheck.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
