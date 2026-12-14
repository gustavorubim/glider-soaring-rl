"""Compare speed and sink against the stock XCSoar polar and an independent dense search."""

import argparse
import itertools
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from cockpit import nominal, polar, speed

HERE = Path(__file__).resolve().parent
DOC = HERE.parent / "docs/cockpit-study"
EXE = HERE / "results/cockpit-study/cockpit_reference.exe"


def reference(binary):
    grid = list(
        itertools.product(
            [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
            [-12.0, -6.0, 0.0, 6.0, 12.0],
            [1.0, 0.9, 0.8],
            [0.0, 45.0, 90.0],
        )
    )
    request = "".join(" ".join(map(str, (*nominal(), *case))) + "\n" for case in grid)
    out = subprocess.run([binary], input=request, text=True, capture_output=True, check=True)
    lines = [tuple(map(float, row.split())) for row in out.stdout.splitlines()]
    return pd.DataFrame(
        [(*case, *ref) for case, ref in zip(grid, lines, strict=True)],
        columns=["mc", "headwind", "clean", "litres", "xc_speed", "xc_sink", "xc_still"],
    )


def check(df):
    rows = []
    for r in df.itertuples():
        coeff = polar(r.clean, r.litres)
        v, _, w = speed(coeff, r.mc, -r.headwind, 0.0)
        still = speed(coeff, r.mc, 0, 0)[0]
        rows.append((v, w, still))
    df[["speed", "sink", "still"]] = rows
    errors = np.abs(df[["xc_speed", "xc_sink", "xc_still"]].to_numpy() - np.array(rows))
    print("XCSoar", len(df), "maximum errors", errors.max(axis=0))
    assert len(df) == 360 and np.max(errors) < 1e-9
    # Crosswind extension: intentionally compare against the objective directly.
    checks = []
    speeds = np.linspace(20, 34, 14001)
    for cross, tail, mc in itertools.product(
        [0, 3, 10, 19, 24, 32, 35], [-15, -4, 0, 4, 12], [0, 0.5, 1, 2, 4]
    ):
        a, b, c = nominal()
        g = tail + np.sqrt(np.maximum(0, speeds**2 - cross**2))
        mask = (g > 0) & (speeds > abs(cross))
        result = speed((a, b, c), mc, tail, cross)
        assert (result is None) == (not mask.any())
        if result:
            objective = ((a * speeds[mask] + b) * speeds[mask] + c + mc) / g[mask]
            ref = speeds[mask][objective.argmin()]
            assert abs(result[0] - ref) < 0.003
            checks.append((cross, tail, mc, result[0], ref, abs(result[0] - ref)))
        else:
            checks.append((cross, tail, mc, None, None, None))
    dense = pd.DataFrame(checks, columns=["crosswind", "tailwind", "mc", "speed", "dense", "error"])
    print(
        "Crosswind",
        len(dense),
        "max error",
        dense.error.max(),
        "untrackable",
        dense.error.isna().sum(),
    )
    return dense


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--binary", type=Path)
    args = p.parse_args()
    path = DOC / "polar.csv"
    df = reference(args.binary) if args.binary else pd.read_csv(path)
    dense = check(df)
    if args.binary:
        df.to_csv(path, index=False)
        dense.to_csv(DOC / "crosswind.csv", index=False)
