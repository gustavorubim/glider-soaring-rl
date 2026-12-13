"""Summarize the two non-development sets and check sparse binary losses explicitly."""

import pandas as pd
from energy_scores import REPORT, contrast, save


def main():
    df = pd.concat(
        [
            pd.read_csv(REPORT / s / "flights.csv").assign(stage=s)
            for s in ("confirmation", "extension")
        ]
    )
    data = df[df.arm.isin(["hybrid", "route"])].copy()
    assert len(data) == 648 and data.groupby("seed").fingerprint.nunique().eq(1).all()
    assert data.seed.nunique() == 324
    assert not set(data.seed) & set(pd.read_csv(REPORT / "development/flights.csv").seed)
    rows = []
    for key, part in [("all", data), *data.groupby("panel")]:
        part = part.copy()
        # Preserve the stage mix as well as each weather family in the bootstrap.
        part["family"] = part.stage + "-" + part.family
        a, b = [part[part.arm == arm].set_index("seed").sort_index() for arm in ("route", "hybrid")]
        row = contrast(part, key, "route", "hybrid")
        for k in ("safe", "finish"):
            loss = int((a[k] < b[k]).sum())
            row[k + "_adverse"] = loss
            row[k + "_count"] = a[k].sum()
            if loss == 0:
                row[k + "_zero_loss_upper"] = 1 - 0.05 ** (1 / len(a))
        rows.append(row)
    results = pd.DataFrame(rows)
    save(REPORT, "route-validation", results)
    print(
        results[
            [
                "panel",
                "starts",
                "common",
                "time_pct",
                "time_pct_lo",
                "time_pct_hi",
                "yaw35_min",
                "finish_adverse",
                "safe_adverse",
                "arrival",
                "faster",
                "slower",
                "unchanged",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
