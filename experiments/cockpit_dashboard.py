"""Build a self-contained, local research replay from the audited archive."""

import hashlib
import json
from pathlib import Path

import numpy as np

REPORT = Path(__file__).resolve().parents[1] / "docs/cockpit-study"


def course(kind):
    path = REPORT / f"{kind}.npz"
    record = json.loads(path.with_suffix(".json").read_text())
    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    rows = record["rows"]
    planes = {}
    with np.load(path) as data:
        wp = data["wp"][:, :2]
        for row in rows:
            key = row["arm"]
            z = data[key]
            d = data[key + "_computer"]
            assert len(z) == 1 + int(row["seconds"])
            # End state has no further control sample. Show the last decision there.
            readings = np.full((len(z), 3), np.nan)
            if len(d):
                assert len(d) == len(z) - 1
                readings[:-1] = d[:, [3, 4, 6]]
                readings[-1] = readings[-2]
            arrays = np.column_stack(
                [
                    z[:, 0],
                    z[:, 1],
                    z[:, 2],
                    z[:, 3] * 3.6,
                    np.degrees(z[:, 4]),
                    z[:, 7],
                    np.degrees(z[:, 8]),
                    readings[:, 0] * 10,
                    readings[:, 1] * 3.6,
                    readings[:, 2],
                ]
            )
            planes[key] = dict(
                result=row["outcome"].replace("_", " ").capitalize(),
                samples=[
                    [int(v) if np.isfinite(v) else None for v in line] for line in np.round(arrays)
                ],
            )
        points = np.vstack([wp, *[data[r["arm"]][:, :2] for r in rows]])
        return dict(
            seed=rows[0]["seed"],
            distance=round(rows[0]["km"], 1),
            planes=planes,
            wp=wp.round().astype(int).tolist(),
            maxHeight=int(max(data[r["arm"]][:, 2].max() for r in rows)) + 10,
            bounds=[points.min(0).tolist(), points.max(0).tolist()],
        )


def main():
    payload = json.dumps(
        {name: course(name) for name in ("shared", "shifted")},
        separators=(",", ":"),
        allow_nan=False,
    )
    template = Path(__file__).with_name("cockpit_dashboard.html").read_text(encoding="utf8")
    (REPORT / "replay.html").write_text(template.replace("/*FLIGHTS*/{}", payload), encoding="utf8")


if __name__ == "__main__":
    main()
