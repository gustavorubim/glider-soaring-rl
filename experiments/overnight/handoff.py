"""Build the evidence package once all locked work and the overnight window have finished."""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import read_rows, save  # noqa: E402


def ready(root):
    try:
        phase = json.loads((root / "state.json").read_text())["phase"]
    except (FileNotFoundError, KeyError):
        return False
    return phase == "overnight computation finished" and all(
        (root / n).is_file()
        for n in (
            "locked.json",
            "replications.json",
            "integrity_challenge.json",
            "street_challenge.json",
            "polar_challenge.json",
            "sounding_challenge.json",
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    r = a.root.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    while not ready(r):
        if not a.wait:
            raise RuntimeError("still waiting for verified final outputs")
        if (r / "STOP").exists():
            return
        time.sleep(20)
    for entry in ("qualify", "report"):
        subprocess.run(
            [
                sys.executable,
                str(EXP / "overnight" / f"{entry}.py"),
                "--root",
                str(r),
                "--out",
                str(out),
            ],
            check=True,
        )
    q = json.loads((out / "qualification.json").read_text())
    dec = q["decision"]
    name = dec["locked_name"]
    rows = read_rows(out / "sealed-episodes.csv")
    by = {
        n: {(x["panel"], x["condition"], x["seed"]): x for x in rows if x["policy"] == n}
        for n in ("cap", "warm", name)
    }

    def matches(panel):
        return [(v, by[name][k]) for k, v in by["cap"].items() if k[0] == panel]

    def film(label, panel, case):
        left, right = case
        cond = left["condition"]
        seed = left["seed"]
        sub = r / "films" / label
        sub.mkdir(parents=True, exist_ok=True)
        for n, row in [("cap", left), (name, right)]:
            with (sub / (n + ".csv")).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerow(row)
        eng = (
            r
            / "snapshots"
            / (
                {"streets": "streets_v1", "polar": "polar_v1", "soundings": "sounding_v1"}.get(
                    panel, "audit_v1"
                )
            )
        )
        dest = EXP.parent / "docs/media/overnight_general" / (label + ".gif")
        subprocess.run(
            [
                sys.executable,
                str(EXP / "overnight/film.py"),
                "--registry",
                str(r / "state.json"),
                "--engine",
                str(eng),
                "--scores",
                str(sub),
                "--policies",
                "cap",
                name,
                "--labels",
                "Capped PPO",
                "Locked candidate",
                "--condition",
                cond,
                "--seed",
                seed,
                "--out",
                str(dest),
                "--title",
                label.replace("-", " ").capitalize(),
            ],
            check=True,
        )
        return dict(
            file=dest.name,
            panel=panel,
            condition=cond,
            seed=int(seed),
            left=left["outcome"],
            right=right["outcome"],
        )

    clips = []
    for panel in ("core", "general", "streets"):
        ps = matches(panel)
        if panel == "streets":
            ps = [pair for pair in ps if pair[0]["condition"].endswith("@streets")]
        gains = [
            pair
            for pair in ps
            if pair[0]["outcome"] != "finished" and pair[1]["outcome"] == "finished"
        ]
        losses = [
            pair
            for pair in ps
            if pair[0]["outcome"] == "finished" and pair[1]["outcome"] != "finished"
        ]
        if gains:
            clips.append(film(panel + "-gain", panel, gains[0]))
        if losses and panel != "streets":
            clips.append(film(panel + "-loss", panel, losses[0]))
    common = [p for p in matches("core") if p[0]["outcome"] == p[1]["outcome"] == "finished"]
    if common:

        def ratio(pair):
            return float(pair[1]["seconds"]) / float(pair[0]["seconds"])

        midpoint = median(map(ratio, common))
        clips.append(
            film(
                "typical-core-finish",
                "core",
                min(common, key=lambda pair: abs(ratio(pair) - midpoint)),
            )
        )
    # Show the first available transfer date regardless of which pilot wins.
    soundings = [
        pair for pair in matches("soundings") if pair[0]["condition"].endswith("@sonde_test")
    ]
    clips.append(
        film(
            "first-transfer-sounding",
            "soundings",
            min(soundings, key=lambda x: x[0]["sounding_day"]),
        )
    )
    save(out / "film-index.json", clips)
    lines = [
        "# Overnight flying results",
        "",
        f"Locked checkpoint: `{name}`. Recommendation: **{dec['tag']}**.",
        "",
        "| Panel | Pilot | Finished | Landouts | Timeouts | Reserve-preserving finishes | Mean low seconds per launch |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for panel, v in q["panels"].items():
        for n, s in v["scores"].items():
            lines.append(
                f"| {panel} | {n} | {s['finished']}/{s['n']} | {s['landouts']} | {s['timeouts']} | {s['safe']} | {s['low_s']:.1f} |"
            )
    lines += [
        "",
        "| Panel | Compared with | Candidate-only / reference-only finishes | Paired sign p | Relative elapsed time on shared finishes |",
        "|---|---|---:|---:|---:|",
    ]
    for panel, v in q["panels"].items():
        for n, s in v["paired"].items():
            ratio = s["elapsed_ratio"]
            lines.append(
                f"| {panel} | {n} | {s['wins']} / {s['losses']} | {s['paired_sign_p']:.3g} | "
                + (f"{ratio:.3f}×" if ratio is not None else "—")
                + " |"
            )
    lines += [
        "",
        "### Flight efficiency on shared finishes",
        "",
        "Each entry is the mean candidate minus reference difference on the same completed courses. "
        "Course speed uses nominal course length divided by elapsed time. Straight flight means bank below 15° "
        "and ground track within 15° of the next waypoint. Circling requires at least 270° in one direction at 15° bank or more.",
        "",
        "| Panel | Reference | Shared finishes | Elapsed min | Circling min | Straight share, pp | Course speed, km/h | Flown km | Lowest altitude, m |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for panel, v in q["panels"].items():
        for ref, stats in v["paired"].items():
            f = stats["shared_flight_efficiency"]
            keys = (
                "elapsed_min_delta",
                "circling_min_delta",
                "straight_share_delta_pp",
                "course_speed_delta_kmh",
                "flown_km_delta",
                "minimum_alt_delta_m",
            )
            values = [f"{f[k]:+.1f}" if f[k] is not None else "—" for k in keys]
            lines.append(
                f"| {panel} | {ref} | {f['common_finishes']} | " + " | ".join(values) + " |"
            )
    lines += [
        "",
        "The paired intervals, independent geometry/energy checks, external domains, raw PPO and repeat-seed results are in "
        "[the qualification record](qualification.json). The first eligible seed with each illustrated discordant "
        "outcome is shown. The typical shared finish is nearest the median elapsed-time ratio.",
        "",
    ]
    for c in clips:
        lines.append(
            f"- [{c['file']}](../media/overnight_general/{c['file']}) — {c['condition']}, seed {c['seed']}"
        )
    lines += [
        "",
        "[All sealed episodes](sealed-episodes.csv) · [Condition scores](conditions.csv) · [Training jobs](training.csv) · [Protocol](../overnight-generalization.md)",
    ]
    (out / "scorecard.md").write_text("\n".join(lines) + "\n")
    save(
        r / "handoff.ready.json",
        dict(candidate=name, tag=dec["tag"], model=dec["model_sha256"], clips=len(clips)),
    )


if __name__ == "__main__":
    main()
