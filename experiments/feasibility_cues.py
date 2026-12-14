"""Isolate information loss. Give the frozen network better static cloud cues only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from feasibility_flights import OUT, PACKAGE, REPORT, SCORES, digest, fingerprint, simulate, study

from soaring_rl.envs.clouds import Cues


def idealize(e):
    # Replace the map only, after noise streams have been initialized.
    t = e.thermals
    e.cues = Cues(
        t._thermal_x.copy(),
        t._thermal_y.copy(),
        e._mean_strength.copy(),
        np.ones(len(e._mean_strength), bool),
    )


def fly(case):
    def attach(audit):
        e = audit.unwrapped
        reset = e.reset

        def paired_reset(**kwargs):
            obs, info = reset(**kwargs)
            if kwargs.get("seed") is not None:
                assert fingerprint(e) == case["fingerprint"]
                idealize(e)
            return obs, info

        e.reset = paired_reset
        return audit

    r = simulate("autonomous", case["level"], case["panel"], case["seed"], observer=attach)
    assert r["energy_error"] < 1e-6
    return dict(
        seed=case["seed"],
        original=case["fingerprint"],
        panel=case["panel"],
        condition=case["condition"],
        **r,
    )


def main(workers):
    lock = json.loads((OUT / "lock.json").read_text())
    for name, h in lock.items():
        assert digest(study.ROOT / name) == h
    assert (
        digest(PACKAGE / "model.zip")
        == json.loads((SCORES.parent / "selection.json").read_text())["weights"]["baseline"]
    )
    src = pd.read_csv(SCORES).query("arm=='baseline'").sort_values("seed")
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        df = pd.DataFrame(list(pool.map(fly, src.to_dict("records"))))
    assert len(df) == df.seed.nunique() == 120
    df.to_csv(REPORT / "cues.csv", index=False)
    print(study.B.totals(df.to_dict("records")))
    print(pd.crosstab([df.panel, df.condition], df.outcome))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=20)
    main(parser.parse_args().workers)
