"""Publish every matched altitude calibration intervention, including failure modes and low finishes."""

import argparse
import csv
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import digest, read_rows  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = a.root.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    stats = json.loads((r / "altimeter-sensitivity.json").read_text())
    all_rows = []
    lines = [
        "# Sensitivity to indicated altitude",
        "",
        "The physical starting states, weather, aircraft, waypoint scorer and true clearance were held fixed. A negative offset makes the cockpit indication lower than the real simulated altitude. Both the learned pilot and the common final-glide controller use this indication. All 240 zero-offset replays reproduced their reference endpoints, times, reserve exposure and waypoint counts.",
        "",
        "| Pilot | Indicated offset, m | Finished / 80 | Landouts | Timeouts | Finishes always ≥300 m | Mean low seconds per launch |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for n, groups in stats.items():
        for bias in (-25, 0, 25):
            v = groups[str(bias)]
            file = r / "altimeter-comparison" / f"{n}.{bias:+d}.csv"
            if digest(file) != v["sha256"]:
                raise ValueError("altimeter results changed")
            rows = read_rows(file)
            if len(rows) != 80:
                raise ValueError("incomplete altimeter comparison")
            all_rows.extend(dict(policy=n, indicated_bias_m=bias, **row) for row in rows)
            m = v["score"]
            lines.append(
                f"| {n} | {bias:+d} | {m['finished']} | {m['landouts']} | {m['timeouts']} | {m['safe']} | {m['low_s']:.1f} |"
            )
    with (out / "altimeter-replays.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)
    lines.extend(
        [
            "",
            "These are development tasks and fixed calibration offsets. The sensitivity includes decisions by both the learned pilot and the glide controller. [Paired results](altimeter-sensitivity.json) · [All 720 flight records](altimeter-replays.csv)",
        ]
    )
    (out / "altimeter-sensitivity.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
