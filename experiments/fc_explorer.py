"""Offline blind comparison. All records are synthetic. There are no external inputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/flight-computer"


def cases():
    forecasts = pd.read_csv(REPORT / "forecasts.csv")
    for row in pd.read_csv(REPORT / "advised.csv").itertuples():
        group = forecasts[forecasts.seed == row.seed].set_index("action")
        data = {}
        with np.load(ROOT / f"experiments/results/computer/forks/{row.seed}.npz") as z:
            for key in ["normal", "leave", "orbit", "center"]:
                item = group.loc[key]
                data[key] = dict(
                    f=round(100 * item.p_finish, 1),
                    r=round(100 * item.p_safe, 1),
                    lo=round(item.q5 / 60),
                    hi=round(item.q95 / 60),
                    cost=round(100 * item.p_score_time, 2),
                    outcome=item.outcome,
                    minimum=round(item.minimum),
                    safe=bool(item.safe),
                    seconds=int(item.seconds - row.tick),
                    alt=np.round(z[key][:300:2, 2]).astype(int).tolist(),
                )
        yield dict(
            seed=row.seed,
            stage=row.panel,
            family=row.family,
            cue=row.action,
            altitude=round(row.height),
            climb=round(row.rate, 2),
            range=round(row.remaining / 1000, 1),
            wind=round(row.along, 1),
            data=data,
        )


if __name__ == "__main__":
    payload = json.dumps(list(cases()), separators=(",", ":"), allow_nan=False)
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    (REPORT / "explorer.html").write_text(page.replace("__CASES__", payload), encoding="utf-8")
