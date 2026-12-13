"""Fresh approaches and blanks for the cockpit-only lift tracker."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import pandas as pd
import roll_study as study
from flight_drills import run
from flight_train import OUT, REPORT


def main():
    (OUT / "tracking").mkdir(exist_ok=True)
    jobs = [
        ("tracking", 92110000 + i, off, w, r, 35000, 800)
        for r in (0, 100, 120, 140, 180)
        for i, (off, w) in enumerate(product([-60, -30, 0, 30, 60], [0, 2] * 4))
    ]
    with ProcessPoolExecutor(max_workers=4, initializer=study.B.one_thread) as pool:
        frame = pd.DataFrame([r for group in pool.map(run, jobs) for r in group])
    assert (
        len(frame) == 1200 and frame.groupby(["radius", "seed"]).fingerprint.nunique().eq(1).all()
    )
    assert frame.groupby(["agent", "arm", "radius"]).size().eq(40).all()
    frame.to_csv(REPORT / "tracking.csv", index=False)
    summary = (
        frame.groupby(["agent", "arm", "radius"])
        .agg(
            captures=("capture", "sum"),
            mean_gain=("energy120", "mean"),
            turning=("circle", "mean"),
            progress=("progress", "mean"),
            activated=("engagements", lambda x: (x > 0).sum()),
        )
        .reset_index()
    )
    summary.to_csv(REPORT / "tracking-summary.csv", index=False)
    print(summary.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
