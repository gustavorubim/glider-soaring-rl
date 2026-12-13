"""Replay a trained pilot and compare every issued action at the aircraft dynamics boundary."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from autonomous import PANELS, frozen, make_vec, study


def verify(folder, case):
    model, settings = frozen(folder)
    if settings["seed"] != case.train_seed or settings["label"] != case.variant:
        raise ValueError("Wrong checkpoint for recorded course")
    vec = make_vec(settings, PANELS[case.panel][1][case.family], case.panel)
    delivered = []
    commands = []
    final_leg = 0
    try:
        vec.seed(int(case.seed))
        obs = vec.reset()
        e = vec.venv.venv.envs[0].unwrapped
        step = e.glider.step

        def capture(*args, **kwargs):
            delivered.append((kwargs["bank_cmd"], kwargs["pitch_cmd"]))
            return step(*args, **kwargs)

        with patch.object(e.glider, "step", capture):
            while True:
                action = model.predict(obs, deterministic=True)[0]
                commands.append(action[0].copy())
                final_leg += int(e.task.current_waypoint.is_finish)
                obs, _, done, (info,) = vec.step(action)
                if done[0]:
                    break
        np.testing.assert_array_equal(commands, delivered)
        audit = info["audit"]
        for k in ("fingerprint", "seconds", "outcome", "safe"):
            if audit[k] != getattr(case, k):
                raise AssertionError(f"Replay changed {k}")
        np.testing.assert_allclose(audit["min_alt"], case.min_alt, rtol=0, atol=1e-7)
        print(
            folder.name,
            case.seed,
            case.outcome,
            len(commands),
            "commands matched,",
            final_leg,
            "on final leg",
        )
    finally:
        vec.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("flights", type=Path)
    args = p.parse_args()
    study.B.one_thread()
    df = pd.read_csv(args.flights)
    # Exercise each mask on the shortest recorded finish, or its longest attempt.
    for variant, part in df.groupby("variant"):
        row = part.sort_values(["finish", "seconds"], ascending=[False, True]).iloc[0]
        if not row.finish:
            row = part.loc[part.seconds.idxmax()]
        verify(args.flights.parent / f"{row.train_seed}-{variant}", row)
