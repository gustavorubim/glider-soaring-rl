"""Summarize the supplemental aircraft-response twins after both nominees are frozen."""

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import digest, execute, measure, paired, read_rows, save  # noqa: E402
from overnight.panels import cases  # noqa: E402
from overnight.response_training_eval import ENGINE, LOCKED_SHIFT  # noqa: E402
from overnight.source_revisions import verified_checkout  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    root = a.root.resolve()
    out = a.out.resolve()
    lock = json.loads((root / "locked.json").read_text())
    state = json.loads((root / "state.json").read_text())
    if state.get("locked") != lock:
        raise ValueError("different final checkpoint locks")
    primary = lock["candidate"]
    fast = json.loads((root / "speed-nomination.json").read_text())["candidate"]
    pilots = {
        c["name"]: c for c in (state["registry"]["cap"], state["registry"]["warm"], primary, fast)
    }
    labels = {"cap": "Capped PPO", "warm": "Warm reference", primary["name"]: "General candidate"}
    if fast["name"] != primary["name"]:
        labels[fast["name"]] = "Speed candidate"
    engine = verified_checkout(root, "static_airframe_v1")
    expected = {
        (label, str(seed + LOCKED_SHIFT))
        for label, _, sky, seed in cases("rank")
        if sky == "reference"
    }
    if len(expected) != 32:
        raise ValueError("expected 32 matched reference-sky starts")

    def fly(c):
        name = c["name"]
        path = root / "locked-response" / (name + ".csv")
        meta = path.with_suffix(".json")
        if not meta.is_file():
            execute(
                root,
                "locked-aircraft-response-" + name,
                [
                    sys.executable,
                    "-u",
                    "experiments/overnight/response_training_eval.py",
                    "--engine",
                    str(engine),
                    "--model",
                    c["model"],
                    "--config",
                    c["config"],
                    "--locked-root",
                    str(root),
                    "--out",
                    str(path),
                ],
                EXP.parent,
            )
        proof = json.loads(meta.read_text())
        if (
            not proof["locked"]
            or proof["engine"] != ENGINE
            or proof["flights"] != 64
            or datetime.fromisoformat(proof["started_utc"]) < datetime.fromisoformat(lock["utc"])
            or proof["model_sha256"] != c["sha256"]
            or proof["config_sha256"] != c["config_sha256"]
            or proof["result_sha256"] != digest(path)
        ):
            raise ValueError("unverified frozen aircraft response scores")
        rows = read_rows(path)
        groups = {
            arm: [x for x in rows if x["cohort"] == arm] for arm in ("reference", "energy_exchange")
        }
        if len(rows) != 64 or any(
            len(rs) != 32 or {(x["condition"], x["seed"]) for x in rs} != expected
            for rs in groups.values()
        ):
            raise ValueError("incorrect set of aircraft-response twins")
        return name, groups, proof

    with ThreadPoolExecutor(a.jobs) as pool:
        flights = list(pool.map(fly, pilots.values()))
    data = {n: g for n, g, _ in flights}
    proofs = {n: pr for n, _, pr in flights}
    comparisons = {}
    all_rows = []
    lines = [
        "# Frozen pilots under two aircraft responses",
        "",
        "Both nominees and the two references flew the same 32 new courses twice. Changing the response alters how quickly airspeed can change and how the aircraft exchanges kinetic energy and altitude. The weather and launch match within each pair. This supplementary test was registered after the development sensitivity appeared and before confirmation. The six original decision panels retain their original scoring rules.",
        "",
        "| Pilot | Finishes, reference → coupled | Reserve finishes, reference → coupled | Coupled-only / reference-only finishes | Shared finishes | Coupled / reference elapsed time on shared finishes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for n, groups in data.items():
        h = paired(groups["reference"], groups["energy_exchange"])
        scores = {k: measure(rs) for k, rs in groups.items()}
        comparisons[n] = dict(
            scores=scores,
            response_effect=h,
            vs_cap={k: paired(data["cap"][k], rs) for k, rs in groups.items()},
            vs_warm={k: paired(data["warm"][k], rs) for k, rs in groups.items()},
        )
        for rs in groups.values():
            all_rows.extend(dict(policy=n, **row) for row in rs)
        before, after = scores["reference"], scores["energy_exchange"]
        ratio = "—" if h["elapsed_ratio"] is None else f"{h['elapsed_ratio']:.3f}"
        lines.append(
            f"| {labels[n]} | {before['finished']} → {after['finished']} | {before['safe']} → {after['safe']} | {h['wins']} / {h['losses']} | {h['common']} | {ratio} |"
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "locked-response-episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)
    save(
        out / "locked-response.json",
        dict(
            lock_utc=lock["utc"],
            general=primary["name"],
            speed=fast["name"],
            pilots=comparisons,
            receipts=proofs,
        ),
    )
    lines += [
        "",
        "[All matched flights](locked-response-episodes.csv) · [Scores, exposure, model identities and paired counts](locked-response.json)",
    ]
    (out / "locked-response.md").write_text("\n".join(lines) + "\n")
    save(root / "locked-response.ready.json", dict(flights=len(all_rows), pilots=len(data)))


if __name__ == "__main__":
    main()
