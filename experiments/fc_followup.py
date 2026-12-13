"""Exploratory replication of the cloud result and the most promising cruise arm."""

from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import roll_study as study
from fc_eval import OUT, PANELS, REPORT, worker

if __name__ == "__main__":
    (OUT / "followup").mkdir(exist_ok=True)
    jobs = [
        ("followup", p, case, arm)
        for i, p in enumerate(PANELS)
        for case in study.launches(114110000 + i * 1000000, 10, PANELS[p][1])
        for arm in ("dark", "cautious")
    ]
    with ProcessPoolExecutor(max_workers=9, initializer=study.B.one_thread) as pool:
        df = pd.DataFrame([f.result() for f in [pool.submit(worker, *j) for j in jobs]])
    df.to_csv(REPORT / "followup.csv", index=False, float_format="%.9g")
    print(df.groupby(["panel", "variant"])[["finish", "safe", "score_time"]].mean())
