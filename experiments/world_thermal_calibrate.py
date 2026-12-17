"""Aggregate track calibration. No recorded flight becomes a training or test example."""

import json

import numpy as np
import world_calibrate as C
from world_thermal import DOCS

from soaring_rl.world import fleet


def dynamics(tracks):
    # A five-second height difference is not a total energy variometer measurement.
    result = {"circle": [], "glide": []}
    for _, x, y, h, u, v, *_ in tracks:
        if len(h) < 120:
            continue
        heading = np.arctan2(np.diff(x) / C.DT - u[:-1], np.diff(y) / C.DT - v[:-1])
        sweep = np.abs(np.convolve(np.diff(np.unwrap(heading)), np.ones(8), "same"))
        climb = np.diff(h) / C.DT
        for key, mask in (("circle", sweep > np.radians(160)), ("glide", sweep < np.radians(30))):
            if mask.sum() < 40:
                continue
            ix = np.flatnonzero(mask)
            change = np.diff(climb)[ix]
            result[key].append(
                (
                    np.std(change),
                    np.quantile(np.abs(change), 0.90),
                    np.corrcoef(climb[ix], climb[ix + 1])[0, 1],
                )
            )
    return {
        k: dict(
            zip(("diff_sd", "p90_abs_change", "lag1"), np.nanmedian(z, 0).tolist(), strict=True)
        )
        for k, z in result.items()
    }


def table(tracks):
    tracks = list(tracks)
    d = C.table(*C.collect(tracks))
    return dict(
        n=d["flights"],
        **{
            k: d[k][1]
            for k in (
                "climb_rate",
                "climb_seconds",
                "climb_gain",
                "climb_radius",
                "glide_sink",
                "glide_airspeed",
                "flight_circling",
                "climb_ws",
                "climb_zi",
            )
        },
        **dynamics(tracks),
    )


def response():
    """Independent deterministic probe of the implemented horizontal surge term at 30 m/s."""
    # Same along-track 1 m/s headwind increment, separate headings. Model uses only the east component.
    return {
        str(deg): round(float(30 / (2 * 9.81) * np.sin(np.radians(deg)) ** 2), 4)
        for deg in (0, 45, 90, 135, 180, 270)
    }


if __name__ == "__main__":
    real = {y: table(C.real(y, str(int(y) + 1))) for y in ("2024", "2026")}
    print("recorded", real)
    ref = json.loads((DOCS.parent / "calibration.json").read_text())["logs 2024"]
    ws, zi = ref["climb_ws"], ref["climb_zi"]
    sims = {}
    for seed in (1, 2, 3, 4, 5):
        ids = C.seeds(
            128,
            (ws[0] - 0.15, ws[2] + 0.15),
            (zi[0] - 100, zi[2] + 100),
            first=964000000 + seed * 1000000,
        )
        for rough in (1.0, 1.6, 2.5):
            tr, _ = C.world(ids, dict(fleet.TUNE, rough=rough), C.PILOTS[1])
            row = table(tr)
            print(seed, rough, row["climb_seconds"], row["circle"]["diff_sd"])
            sims[f"{seed}-{rough}"] = row
    (DOCS / "calibration.json").write_text(
        json.dumps(
            dict(logs=real, simulation=sims, pre_filter_surge=response()), indent=1, allow_nan=False
        )
        + "\n"
    )
