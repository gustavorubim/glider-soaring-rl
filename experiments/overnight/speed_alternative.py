"""Freeze a speed-oriented alternative before test access and compare it after the main lock."""

import argparse
import csv
import json
import shlex
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.campaign import final_panel  # noqa: E402
from overnight.exact_replication import differences, source_for  # noqa: E402
from overnight.lab import candidate, digest, execute, measure, save, score  # noqa: E402
from overnight.panels import cases  # noqa: E402
from overnight.provenance import verify_training  # noqa: E402
from overnight.qualify import compare, table  # noqa: E402


def stricter(a, b, pair):
    return (
        b["finished"] > a["finished"]
        and b["safe"] >= a["safe"]
        and b["landouts"] <= a["landouts"]
        and b["low_s"] <= a["low_s"]
        and b["cost"] <= a["cost"]
        and pair["common"] > 0
        and pair["elapsed_ratio"] <= 1.0
        and pair["circle_minutes_delta"] <= 0
    )


def nominate(root, state):
    target = root / "speed-nomination.json"
    if target.exists():
        return json.loads(target.read_text())
    if (root / "locked.json").exists() or any((root / "bench").glob("core-*/*.json")):
        raise RuntimeError("speed nomination must precede final test access")
    ranking = state["rank"]
    eligible = [
        n
        for n, b in ranking.items()
        if n not in ("cap", "warm")
        and all(stricter(ranking[ref], b, b["vs_" + ref]) for ref in ("cap", "warm"))
    ]
    if not eligible:
        raise ValueError("no candidate meets all strict speed and reserve checks")
    name = max(
        eligible, key=lambda n: (ranking[n]["finished"], ranking[n]["safe"], -ranking[n]["cost"])
    )
    rec = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        candidate=state["registry"][name],
        selection="more finishes, no more low seconds, landouts, normalized deadline cost, shared time or circling, and no fewer reserve finishes than either reference",
        ranking=ranking[name],
        eligible_names=eligible,
        training_repeats=[18111, 18112],
        panels=["general", "core", "stress", "streets", "polar", "soundings"],
        primary_comparisons=["general", "core"],
        primary_compound_sign_threshold=0.025,
    )
    save(target, rec)
    return rec


def repeats(root, nomination):
    original = nomination["candidate"]
    cfg = json.loads(Path(original["config"]).read_text())
    engine = source_for(root, cfg)
    source = root / "logs" / f"{cfg['name']}-{cfg['seed']}.log"
    first = source.read_text().splitlines()[0]
    args = json.loads(first) if first.startswith("[") else shlex.split(first)
    checkpoint = Path(original["model"]).name
    records = {}
    for seed in nomination["training_repeats"]:
        name = "speed_nominee_repeat"
        folder = root / "trials" / name / f"seed{seed}"
        cmd = args.copy()
        for flag, val in (("--name", name), ("--seed", str(seed)), ("--out", str(root / "trials"))):
            cmd[cmd.index(flag) + 1] = val
        cmd[0] = sys.executable
        if not (folder / "summary.json").exists():
            execute(root, f"{name}-{seed}", cmd, engine)
        cand = candidate(
            f"{name}.s{seed}.k" + checkpoint.removeprefix("model_").removesuffix(".zip"),
            folder / "ckpt" / checkpoint,
            folder / "config.json",
        )
        if differences(root, cfg, json.loads((folder / "config.json").read_text())):
            raise ValueError("speed replication differed from the archived training recipe")
        rows = score(root, root / "snapshots/audit_v1", cand, "rank")
        records[cand["name"]] = dict(model_sha256=cand["sha256"], **measure(rows))
    save(root / "speed-replication.json", records)


def wait_for_scores(root, panel, models):
    count = len(cases(panel))
    while True:
        n = [
            sum(
                json.loads(p.read_text())["episodes"]
                for p in (root / "bench").glob(f"{panel}-*/{m['name']}.json")
            )
            for m in models
        ]
        if all(v >= count for v in n):
            return
        if (root / "STOP").exists():
            raise RuntimeError("campaign stopped")
        time.sleep(20)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--jobs", default=2, type=int)
    a = p.parse_args()
    root = a.root.resolve()
    state = json.loads((root / "state.json").read_text())
    nomination = nominate(root, state)
    pick = nomination["candidate"]
    provenance = verify_training(root, pick)
    print("nominated", pick["name"], pick["sha256"], flush=True)
    with ThreadPoolExecutor(1) as pool:
        replication = pool.submit(repeats, root, nomination)
        while not (root / "locked.json").exists():
            if (root / "STOP").exists():
                return
            time.sleep(20)
        primary = json.loads((root / "locked.json").read_text())["candidate"]
        refs = [state["registry"]["cap"], state["registry"]["warm"]]
        if (
            digest(pick["model"]) != pick["sha256"]
            or digest(pick["config"]) != pick["config_sha256"]
        ):
            raise ValueError("speed nominee changed after precommit")
        domains = {
            "general": "audit_v1",
            "core": "audit_v1",
            "stress": "audit_v1",
            "streets": "streets_v1",
            "polar": "polar_v1",
            "soundings": "sounding_v1",
        }
        out = root / "speed-alternative"
        out.mkdir(exist_ok=True)
        panels = {}
        external = {}
        for panel in nomination["panels"]:
            if pick["sha256"] != primary["sha256"]:
                final_panel(root, root / "snapshots" / domains[panel], [pick], panel, a.jobs)
            wait_for_scores(root, panel, [*refs, primary])
            rr = table(root, panel, pick)
            models = {c["name"]: table(root, panel, c) for c in [*refs, primary]}
            scorecard = measure(rr)
            comparisons = {n: compare(rows, rr) for n, rows in models.items()}
            panels[panel] = dict(
                scores=scorecard,
                paired=comparisons,
                reference_scores={n: measure(rows) for n, rows in models.items()},
                strict={
                    n: stricter(measure(rows), scorecard, comparisons[n])
                    for n, rows in models.items()
                },
            )
            for variant in ("streets", "polar", "sonde_test"):
                subset = [x for x in rr if x["condition"].endswith("@" + variant)]
                if not subset:
                    continue
                cap = [x for x in models["cap"] if x["condition"].endswith("@" + variant)]
                stats, b = measure(subset), measure(cap)
                external[variant] = dict(
                    finished_delta=stats["finished"] - b["finished"],
                    landout_delta=stats["landouts"] - b["landouts"],
                )
            with (out / (panel + ".csv")).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rr[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rr)
            save(out / (panel + ".json"), panels[panel])
        # Separate seed block avoids racing the primary integrity job if both nominees coincide.
        eng = root / "snapshots/kinematics_v1"
        if pick["name"] == primary["name"]:
            while not (root / "integrity_challenge.json").exists():
                time.sleep(20)
            physical = json.loads((root / "integrity_challenge.json").read_text())[pick["name"]]
        else:
            still = score(root, eng, pick, "null")
            normal = score(root, eng, pick, "screen", shift=57000000)
            hidden = score(root, eng, pick, "screen", shift=57000000, neutral=True)
            if normal != hidden or any(x["outcome"] != "landed_out" for x in still):
                raise ValueError("speed alternative failed its independent physical controls")
            physical = dict(
                no_lift=measure(still), neutral_matches=len(normal), kinematics=measure(normal)
            )
        replication.result()
    meets = all(
        panels[p]["strict"][r["name"]] and panels[p]["paired"][r["name"]]["paired_sign_p"] < 0.025
        for p in nomination["primary_comparisons"]
        for r in refs
    )
    save(
        root / "speed-alternative-complete.json",
        dict(
            name=pick["name"],
            sha256=pick["sha256"],
            primary=primary["name"],
            panels=panels,
            physical_controls=physical,
            provenance=provenance,
            training_repeats=json.loads((root / "speed-replication.json").read_text()),
            strict_evidence=meets,
            external_domains=external,
        ),
    )


if __name__ == "__main__":
    main()
