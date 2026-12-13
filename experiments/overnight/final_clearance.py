"""Report actual reserve breaches on every start, successful flights, and shared successes."""

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.clearance_exposure import paired_profile, profile  # noqa: E402
from overnight.lab import read_rows, save  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    r = a.root.resolve()
    out = a.out.resolve()
    while not (r / "joint-handoff.ready.json").exists():
        if not a.wait:
            raise ValueError("waiting for joint final scores")
        if (r / "STOP").exists():
            return
        time.sleep(20)
    joint = json.loads((out / "joint-comparison.json").read_text())
    labels = joint["pilots"]
    fast = json.loads((r / "speed-nomination.json").read_text())["candidate"]["name"]
    general = json.loads((r / "locked.json").read_text())["candidate"]["name"]
    all_rows = defaultdict(list)
    for x in read_rows(out / "sealed-episodes.csv"):
        all_rows[x["policy"]].append(x)
    if fast not in all_rows:
        all_rows[fast] = read_rows(out / "speed-alternative-episodes.csv")
    doc = [
        "# Ground clearance on completed and failed tasks",
        "",
        "The landout floor is 150 m. The reported reserve is 300 m. Seconds are accumulated below reserve, including separate visits during one flight.",
        "",
        "| Panel | Pilot | Starts below reserve | Finishes below reserve | Finishes >5 min below reserve | Longest total low time on one finish, min |",
        "|---|---|---:|---:|---:|---:|",
    ]
    records = {}
    examples = []
    for panel in joint["panels"]:
        by = {n: [x for x in rows if x["panel"] == panel] for n, rows in all_rows.items()}
        cap = {(x["condition"], x["seed"]): x for x in by["cap"]}
        records[panel] = {}
        for n, rows in by.items():
            info = profile(rows)
            records[panel][n] = dict(
                **info,
                vs_cap=paired_profile(by["cap"], rows),
                vs_warm=paired_profile(by["warm"], rows),
            )
            worst = info["max_low_s_on_finish"]
            doc.append(
                f"| {panel} | {labels[n]} | {info['starts_below_reserve']}/{info['starts']} | {info['finishes_below_reserve']}/{info['finishes']} | {info['finishes_over_five_minutes_low']} | "
                + ("—" if worst is None else f"{worst / 60:.1f}")
                + " |"
            )
            if n in (fast, general) and panel in ("core", "general"):
                for x in rows:
                    ref = cap[x["condition"], x["seed"]]
                    if x["outcome"] == ref["outcome"] == "finished" and float(x["low_s"]) > 0:
                        examples.append((float(x["low_s"]), n, ref, x))
    doc += [
        "",
        "### Changes on the same successful flights",
        "",
        "| Panel | Candidate | Reference | Shared finishes | Newly below reserve | Recovered full reserve | Difference in low seconds per shared finish | Rescues dipping below reserve / all rescues |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for panel in ("core", "general"):
        for n in dict.fromkeys([general, fast]):
            for ref in ("cap", "warm"):
                k = records[panel][n]["vs_" + ref]
                delta = k["shared_mean_low_s_delta"]
                doc.append(
                    f"| {panel} | {labels[n]} | {labels[ref]} | {k['shared']} | {k['new_breaches']} | {k['recovered_reserve']} | "
                    + ("—" if delta is None else f"{delta:+.1f}")
                    + f" | {k['rescued_after_breach']}/{k['rescued']} |"
                )
    replay = None
    if examples:
        _, n, ref, x = max(examples, key=lambda e: e[0])
        sub = r / "films/held-reserve"
        sub.mkdir(parents=True, exist_ok=True)
        args = ["--root", str(r), "--engine", str(r / "snapshots/audit_v1")]
        spells = {}
        for who, row in (("cap", ref), (n, x)):
            path = sub / (who + ".csv")
            with path.open("w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(row))
                wr.writeheader()
                wr.writerow(row)
            output = sub / (who + ".json")
            subprocess.run(
                [
                    sys.executable,
                    str(EXP / "overnight/clearance_trace.py"),
                    *args,
                    "--policy",
                    who,
                    "--scores",
                    str(path),
                    "--out",
                    str(output),
                ],
                check=True,
            )
            spells[who] = json.loads(output.read_text())
        dest = EXP.parent / "docs/media/overnight_general/locked-reserve.gif"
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
                "cap",
                n,
                "--labels",
                labels["cap"],
                labels[n],
                "--condition",
                x["condition"],
                "--seed",
                x["seed"],
                "--out",
                str(dest),
                "--title",
                "Ground clearance on a shared finish",
            ],
            check=True,
        )
        replay = dict(
            panel=x["panel"],
            condition=x["condition"],
            seed=x["seed"],
            candidate=n,
            intervals=spells,
        )
        longest = spells[n][0]["longest_low_s"]
        doc.extend(
            [
                "",
                f"The example is the core or shifted shared finish with the greatest accumulated low time for either nominated candidate. On {x['condition']}, seed {x['seed']}, {labels[n]} spent {float(x['low_s']) / 60:.1f} minutes below reserve, including one continuous spell of {longest / 60:.1f} minutes, and reached {float(x['min_alt']):.0f} m. The capped reference spent {float(ref['low_s']) / 60:.1f} minutes below reserve and reached {float(ref['min_alt']):.0f} m. [Replay](../media/overnight_general/locked-reserve.gif)",
            ]
        )
    save(out / "clearance-exposure.json", dict(panels=records, replay=replay))
    (out / "clearance.md").write_text("\n".join(doc) + "\n")
    dest = out / "decision.md"
    text = dest.read_text()
    link = "[Ground-clearance exposure and paired breaches](clearance.md)"
    if link not in text:
        dest.write_text(text + "\n" + link + "\n")
    save(r / "clearance-handoff.ready.json", dict(replay=replay is not None, panels=len(records)))


if __name__ == "__main__":
    main()
