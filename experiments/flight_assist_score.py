"""Audit every centering handoff and pair against the corresponding unassisted controller."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from flight_assist import OUT, REPORT, digest, verify
from flight_scores import save
from phase_analysis import compare
from roll_analysis import examine, summarize


def main():
    manifest = json.loads((REPORT / "assist.json").read_text())
    for file, h in manifest["inputs"].items():
        assert digest(Path(__file__).with_name(file)) == h
    data = []
    for panel, plan in manifest["panels"].items():
        for family, seed, n in plan["starts"]:
            for arm in ("original", "tracker"):
                path = OUT / panel / f"{seed}-completion-{arm}.npz"
                with np.load(path) as z:
                    row, _ = examine(z)
                row["speed_kmh"] = 3600 * row["km"] / row["seconds"] if row["finish"] else np.nan
                assert (row["family"], row["seed"], row["arm"], row["n_points"]) == (
                    family,
                    seed,
                    arm,
                    n + 2,
                )
                activity = verify(path) if arm == "tracker" else np.zeros(1, bool)
                data.append(
                    dict(
                        panel=panel,
                        active_s=int(activity.sum()),
                        activations=int((np.diff(np.r_[0, activity]) > 0).sum()),
                        **row,
                    )
                )
    df = pd.DataFrame(data)
    assert len(df) == 320 and df.groupby("seed").fingerprint.nunique().eq(1).all()
    save("assist-flights", df)
    common = df[df.panel != "extra"]
    pairs = []
    for panel, part in [("all", common), *df.groupby("panel")]:
        pairs.append(
            compare(
                part[part.arm == "tracker"],
                part[part.arm == "original"],
                panel,
                "completion",
                "tracker",
                "original",
            )
        )
    save("assist-effects", pd.DataFrame(pairs))
    save("assist-families", summarize(df, ["panel", "family", "arm"]))
    summary = summarize(pd.concat([df, common.assign(panel="all")]), ["panel", "arm"])
    save("assist-summary", summary)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
