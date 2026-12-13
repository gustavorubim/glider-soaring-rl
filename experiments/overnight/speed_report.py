"""Publish the precommitted speed comparison and one representative locked flight."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import digest, save  # noqa: E402
from overnight.qualify import table  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    a = parser.parse_args()
    r = a.root.resolve()
    out = a.out.resolve()
    while not all(
        (r / p).exists() for p in ("speed-alternative-complete.json", "handoff.ready.json")
    ):
        if not a.wait:
            raise RuntimeError("waiting for finalized speed and general reports")
        if (r / "STOP").exists():
            return
        time.sleep(20)
    out.mkdir(parents=True, exist_ok=True)
    speed = json.loads((r / "speed-alternative-complete.json").read_text())
    nomination = json.loads((r / "speed-nomination.json").read_text())["candidate"]
    primary = json.loads((r / "locked.json").read_text())["candidate"]
    if nomination["sha256"] != speed["sha256"] or digest(nomination["model"]) != speed["sha256"]:
        raise ValueError("speed candidate differs from nomination")
    name = nomination["name"]
    if primary["name"] != speed["primary"]:
        raise ValueError("primary nomination changed")
    rows = []
    for panel, v in speed["panels"].items():
        flights = table(r, panel, nomination)
        if v["scores"]["n"] != len(flights):
            raise ValueError("incorrect speed panel count")
        rows.extend(dict(panel=panel, **f) for f in flights)
    with (out / "speed-alternative-episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    integrity = speed["physical_controls"]
    if (
        integrity["no_lift"]["landouts"] != 12
        or integrity["neutral_matches"] != 24
        or integrity["kinematics"]["max_energy_error"] > 1e-6
    ):
        raise ValueError("speed physical controls did not pass")
    alerts = [p.name for p in (r / "integrity-alerts").glob("*.json")]
    practical = (
        speed["strict_evidence"]
        and not alerts
        and all(
            d["finished_delta"] >= 0 and d["landout_delta"] <= 0
            for d in speed["external_domains"].values()
        )
    )
    speed["decision"] = "qualified for speed review" if practical else "research candidate only"
    speed["integrity_alerts"] = alerts
    save(out / "speed-qualification.json", speed)
    lines = [
        "# Speed alternative",
        "",
        f"Precommitted checkpoint `{name}`. **{speed['decision'].capitalize()}.**",
        "",
        "Each row compares the speed alternative to the reference on identical courses and weather. Elapsed time and circling are paired only on shared finishes.",
        "",
        "| Panel | Reference | Speed pilot finishes | Reference finishes | Landouts, speed / ref | Reserve finishes, speed / ref | Shared finishes | Elapsed ratio | Circling difference, min | Paired p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for panel, info in speed["panels"].items():
        b = info["scores"]
        for ref, s in info["paired"].items():
            old = info["reference_scores"][ref]
            time_text = f"{s['elapsed_ratio']:.3f}×" if s["common"] else "—"
            circle = f"{s['circle_minutes_delta']:+.1f}" if s["common"] else "—"
            lines.append(
                f"| {panel} | {ref} | {b['finished']}/{b['n']} | {old['finished']}/{old['n']} | {b['landouts']} / {old['landouts']} | {b['safe']} / {old['safe']} | {s['common']} | {time_text} | {circle} | {s['paired_sign_p']:.3g} |"
            )
    if primary["name"] != name:
        left = {(v["condition"], v["seed"]): v for v in table(r, "core", primary)}
        right = {(v["condition"], v["seed"]): v for v in table(r, "core", nomination)}
        common = [k for k in left if left[k]["outcome"] == right[k]["outcome"] == "finished"]
        if common:

            def ratio(k):
                return float(right[k]["seconds"]) / float(left[k]["seconds"])

            mid = median(map(ratio, common))
            k = min(sorted(common), key=lambda k: abs(ratio(k) - mid))
            sub = r / "films/locked-speed-comparison"
            sub.mkdir(parents=True, exist_ok=True)
            for c, v in [(primary, left[k]), (nomination, right[k])]:
                with (sub / (c["name"] + ".csv")).open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(v))
                    w.writeheader()
                    w.writerow(v)
            film = EXP.parent / "docs/media/overnight_general/locked-speed-comparison.gif"
            subprocess.run(
                [
                    sys.executable,
                    str(EXP / "overnight/film.py"),
                    "--registry",
                    str(r / "state.json"),
                    "--engine",
                    str(r / "snapshots/audit_v1"),
                    "--scores",
                    str(sub),
                    "--policies",
                    primary["name"],
                    name,
                    "--labels",
                    "General candidate",
                    "Speed candidate",
                    "--condition",
                    k[0],
                    "--seed",
                    k[1],
                    "--out",
                    str(film),
                    "--title",
                    "Locked policies on a shared finish",
                ],
                check=True,
            )
            lines.extend(
                [
                    "",
                    f"Seed {k[1]} in {k[0]} is the shared core finish nearest the median time ratio. [Replay](../media/overnight_general/locked-speed-comparison.gif)",
                ]
            )
        if not alerts:
            model_dir = EXP.parent / "models/overnight_speed_candidate"
            model_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(nomination["model"], model_dir / "model.zip")
            cfg = json.loads(Path(nomination["config"]).read_text())
            cfg.update(
                sky_profile="reference",
                speed_guidance="route",
                out="experiments/results/night_20261212",
                bc_demos=None,
                selected_candidate=name,
                qualification=speed["decision"],
            )
            save(model_dir / "config.json", cfg)
            if digest(model_dir / "model.zip") != nomination["sha256"]:
                raise ValueError("packaged speed weights differ")
    lines.extend(
        [
            "",
            "[Nomination](speed-nomination.json) · [Complete qualification with independent training repeats](speed-qualification.json) · [All speed-alternative flights](speed-alternative-episodes.csv)",
        ]
    )
    (out / "speed-scorecard.md").write_text("\n".join(lines) + "\n")
    save(
        r / "speed-handoff.ready.json",
        dict(name=name, decision=speed["decision"], sha256=speed["sha256"]),
    )


if __name__ == "__main__":
    main()
