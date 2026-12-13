"""Evaluate a locked candidate and matched references on complete, date-disjoint soundings."""

import argparse
import json
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.campaign import final_panel  # noqa: E402
from overnight.lab import event, measure, paired, save  # noqa: E402
from soaring_rl.envs.observed_wind import catalogue  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    r = a.root.resolve()
    while not (r / "locked.json").exists():
        if not a.wait:
            raise ValueError("test is sealed until model lock")
        if (r / "STOP").exists():
            return
        time.sleep(20)
    lock = json.loads((r / "locked.json").read_text())["candidate"]
    reg = json.loads((r / "state.json").read_text())["registry"]
    if lock != reg[lock["name"]]:
        raise ValueError("candidate identity differs from model lock")
    chosen = [reg["cap"], reg["warm"], lock]
    data = final_panel(r, a.engine.resolve(), chosen, "soundings", a.jobs)
    report = {}
    expected = {day for day, _ in catalogue()[1]["transfer"]}
    for name, rows in data.items():
        aa = {v["sounding_day"]: v for v in rows if v["condition"].endswith("@sonde_test")}
        bb = {v["sounding_day"]: v for v in rows if v["condition"].endswith("@sonde_log_test")}
        if aa.keys() != expected or bb.keys() != expected or len(rows) != 2 * len(expected):
            raise ValueError("incomplete launch days")
        for day in expected:
            if (
                aa[day]["wind_twin_fingerprint"] != bb[day]["wind_twin_fingerprint"]
                or aa[day]["seed"] != bb[day]["seed"]
            ):
                raise ValueError("matched soundings differ in scenario construction")
            if abs(float(aa[day]["wind_1000_mps"]) - float(bb[day]["wind_1000_mps"])) > 1e-7:
                raise ValueError("matched one-km wind differs")
    for mode in ("sonde_test", "sonde_log_test"):
        tab = {
            n: [x for x in rows if x["condition"].endswith("@" + mode)] for n, rows in data.items()
        }
        report[mode] = {
            n: dict(
                **measure(rows), vs_cap=paired(tab["cap"], rows), vs_warm=paired(tab["warm"], rows)
            )
            for n, rows in tab.items()
        }
    save(r / "sounding_challenge.json", report)
    event(r, "sounding_challenge_complete", locked_sha256=lock["sha256"], dates=len(expected))


if __name__ == "__main__":
    main()
