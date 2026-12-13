"""Separate the learned policy from final-glide guidance on the same locked shifted flights."""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.efficiency import shared_efficiency  # noqa: E402
from overnight.lab import measure, paired, save, score  # noqa: E402
from overnight.panels import cases  # noqa: E402
from overnight.qualify import table  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    root = a.root.resolve()
    out = a.out.resolve()

    def until(ready):
        while not ready():
            if not a.wait:
                raise ValueError("waiting for locked shifted-task receipts")
            if (root / "STOP").exists():
                raise SystemExit(0)
            time.sleep(20)

    until(lambda: (root / "locked.json").exists())
    primary = json.loads((root / "locked.json").read_text())["candidate"]
    speed = json.loads((root / "speed-nomination.json").read_text())["candidate"]
    reg = json.loads((root / "state.json").read_text())["registry"]
    names = list(dict.fromkeys(("cap", "warm", primary["name"], speed["name"])))
    panel = cases("general")
    labels = list(dict.fromkeys(v[0] for v in panel))
    selected = {(k, str(seed)) for k in labels for seed in [v[3] for v in panel if v[0] == k][:5]}
    aux = root / "locked-raw-policy"
    aux.mkdir(exist_ok=True)

    # Keep raw-policy scores in their own cache. The official panel contains the declared common controller.
    def run_one(job):
        n, k = job
        return n, score(
            aux,
            root / "snapshots/audit_v1",
            reg[n],
            "general",
            condition=k,
            offset=0,
            count=5,
            mode="off",
        )

    raw = {n: [] for n in names}
    with ThreadPoolExecutor(a.jobs) as pool:
        for n, rows in pool.map(run_one, [(n, k) for k in labels for n in names]):
            raw[n].extend(rows)
    result = {}
    all_rows = []
    for n in names:

        def ready():
            return sum(
                json.loads(f.read_text())["episodes"]
                for f in (root / "bench").glob("general-*/" + n + ".json")
            ) >= len(panel)

        until(ready)
        guided = [
            x for x in table(root, "general", reg[n]) if (x["condition"], x["seed"]) in selected
        ]
        if len(guided) != len(selected) or len(raw[n]) != len(selected):
            raise ValueError("missing guidance comparison")
        result[n] = dict(
            raw=measure(raw[n]),
            guided=measure(guided),
            guidance_effect=paired(raw[n], guided),
            shared=shared_efficiency(raw[n], guided),
        )
        for kind, group in (("off", raw[n]), ("route", guided)):
            all_rows.extend(dict(policy=n, guidance=kind, **x) for x in group)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "locked-guidance.json", result)
    with (out / "locked-guidance-episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for x in all_rows for k in x)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(all_rows)
    lines = [
        "# Learned policy and final-glide guidance",
        "",
        "Each pair uses identical weights and the same 35 shifted courses: the first five seeds in each of seven families. The general and speed policies were both fixed before these evaluations. The only change is whether the common whole-route final-glide controller can override the learned pilot when the remaining course is considered affordable.",
        "",
        "| Pilot | Finishes, policy alone / guided | Landouts, alone / guided | Shared finishes | Guided time ratio | Guided circling difference, min |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for n, v in result.items():
        h = v["guidance_effect"]
        ratio = "—" if h["elapsed_ratio"] is None else f"{h['elapsed_ratio']:.3f}"
        circle = "—" if h["circle_minutes_delta"] is None else f"{h['circle_minutes_delta']:+.1f}"
        lines.append(
            f"| {n} | {v['raw']['finished']} / {v['guided']['finished']} | {v['raw']['landouts']} / {v['guided']['landouts']} | {h['common']} | {ratio} | {circle} |"
        )
    lines += [
        "",
        "[Physical outcomes for every flight](locked-guidance-episodes.csv) · [Shared-finish, clearance and deadline measurements](locked-guidance.json)",
    ]
    (out / "locked-guidance.md").write_text("\n".join(lines) + "\n")
    save(root / "locked-guidance.ready.json", dict(policies=len(names), flights=len(all_rows)))


if __name__ == "__main__":
    main()
