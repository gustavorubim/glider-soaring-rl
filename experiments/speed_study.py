"""Run the predeclared speed/reserve comparison after the six matched PPO training jobs."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import run
import torch
from speed_eval import evaluate
from stable_baselines3 import PPO

from soaring_rl.envs.task_generator import CORE_BUCKETS, REAL_BUCKETS, TEST_BUCKETS

VAL_BUCKETS = ("boss", "dens_1", "wind_2", "width_250m", "km_100", "km_200")
BUCKETS = list({**TEST_BUCKETS, **REAL_BUCKETS})
INCUMBENT = run.REPO / "models/cloud_map_agent_cap"
LEARNED = tuple(f"{arm}_{seed}" for arm in ("clock", "reserve") for seed in (0, 1))
CANDIDATES = ("final", "cruise", *LEARNED, "reserve_0_final", "reserve_1_final")
POLICIES = ("incumbent", *CANDIDATES, "control_0", "control_1")
models = {}


def policy_files(name, out):
    if name in ("incumbent", "final", "cruise", "route"):
        return (
            INCUMBENT / "model.zip",
            INCUMBENT / "config.json",
            "off" if name == "incumbent" else name,
        )
    arm, seed, *mode = name.split("_")
    folder = out / arm / f"seed{seed}"
    return folder / "ckpt/model_250000.zip", folder / "config.json", mode[0] if mode else "off"


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def fly(job):
    out, split, name, bucket, start, count = job
    path = out / "flights" / split / name / bucket / f"{start}.csv"
    checkpoint, config, mode = policy_files(name, out)
    if checkpoint not in models:
        torch.set_num_threads(1)
        models[checkpoint] = PPO.load(checkpoint, device="cpu")
    cfg = json.loads(config.read_text())
    rows = evaluate(models[checkpoint], cfg, mode, bucket, start, count)
    write_rows(path, [dict(policy=name, **r) for r in rows])
    return rows


def schedule(pool, out, split, plan):
    jobs = []
    # Shard long episodes across CPU cores. Simulation seeds and weights stay fixed.
    for name, bucket, count in plan:
        base = (100000 if split.endswith("validation") else 30000) + 1000 * BUCKETS.index(bucket)
        for off in range(0, count, 3):
            jobs.append((out, split, name, bucket, base + off, min(3, count - off)))
    jobs.sort(key=lambda j: (j[3] not in ("km_300", "km_200"), j[4], j[2]))
    data = {}
    for job, rows in zip(jobs, pool.map(fly, jobs)):
        name = job[2]
        data.setdefault(name, []).extend(rows)
    ordered = [
        dict(policy=name, **row)
        for name in data
        for row in sorted(data[name], key=lambda r: (r["bucket"], r["seed"]))
    ]
    write_rows(out / f"{split}.csv", ordered)
    return data


def paired(reference, rows):
    ref = {(r["bucket"], int(r["seed"])): r for r in reference}
    ids = [(r["bucket"], int(r["seed"])) for r in rows]
    if len(ref) != len(reference) or len(set(ids)) != len(ids):
        raise ValueError("Duplicate episode")
    pairs = [(ref[k], r) for k, r in zip(ids, rows)]
    for a, b in pairs:
        if any(a[k] != b[k] for k in ("task_km", "limit_s", "wind", "density", "radius", "shape")):
            raise ValueError("Scenarios differ")
    return pairs


def summary(ref, rows):
    pairs = paired(ref, rows)
    common = [(a, b) for a, b in pairs if a["outcome"] == b["outcome"] == "finished"]

    def average_change(key, scale=1.0):
        return mean((float(b[key]) - float(a[key])) / scale for a, b in common) if common else None

    def fraction_share(key):
        return (
            100
            * mean(
                float(b[key]) / float(b["seconds"]) - float(a[key]) / float(a["seconds"])
                for a, b in common
            )
            if common
            else None
        )

    return dict(
        n=len(rows),
        finished=sum(r["outcome"] == "finished" for r in rows),
        landouts=sum(r["outcome"] == "landed_out" for r in rows),
        timeouts=sum(r["outcome"] == "timeout" for r in rows),
        safe_finishes=sum(int(r["safe_finish"]) for r in rows),
        low_flights=sum(float(r["low_s"]) > 0 for r in rows),
        low_time_pct=100
        * sum(float(r["low_s"]) for r in rows)
        / sum(float(r["seconds"]) for r in rows),
        scored_time=mean(float(r["scored_time"]) for r in rows),
        common=len(common),
        time_saved_pct=100 * mean(1 - float(b["seconds"]) / float(a["seconds"]) for a, b in common)
        if common
        else None,
        minutes_saved=-average_change("seconds", 60) if common else None,
        circle_minutes=average_change("circle_s", 60),
        circle_share_pp=fraction_share("circle_s"),
        straight_share_pp=fraction_share("straight_s"),
        new_finishes=sum(
            a["outcome"] != "finished" and b["outcome"] == "finished" for a, b in pairs
        ),
        lost_finishes=sum(
            a["outcome"] == "finished" and b["outcome"] != "finished" for a, b in pairs
        ),
    )


def eligible(base, cand):
    return (
        cand["common"] > 0
        and cand["finished"] >= base["finished"]
        and cand["landouts"] <= base["landouts"]
        and cand["safe_finishes"] >= base["safe_finishes"]
        and cand["low_flights"] <= base["low_flights"]
        and cand["low_time_pct"] <= base["low_time_pct"]
        and cand["time_saved_pct"] >= 1.0
        and cand["circle_minutes"] < 0
        and cand["scored_time"] < base["scored_time"]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, required=True, help="parent directory of completed training runs"
    )
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument(
        "--route-followup",
        action="store_true",
        help="replay the separately declared whole-route follow-up",
    )
    a = p.parse_args()
    out = a.out.resolve()
    if a.route_followup:
        with ProcessPoolExecutor(a.jobs) as pool:
            schedule(pool, out, "route_validation", [("route", b, 8) for b in VAL_BUCKETS])
            schedule(pool, out, "route_test", [("route", b, 30) for b in REAL_BUCKETS])
        return
    manifest = {}
    for name in POLICIES:
        model, cfg, mode = policy_files(name, out)
        manifest[name] = dict(
            model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
            config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(),
            guidance=mode,
        )
    (out / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with ProcessPoolExecutor(a.jobs) as pool:
        val = schedule(pool, out, "validation", [(n, b, 8) for n in POLICIES for b in VAL_BUCKETS])
        base = val["incumbent"]
        scores = {n: summary(base, rows) for n, rows in val.items()}
        valid = [n for n in CANDIDATES if eligible(scores["incumbent"], scores[n])]
        winner = max(valid, key=lambda n: scores[n]["time_saved_pct"]) if valid else "final"
        # Evaluate the strongest guardrail-passing pure PPO model, or the highest completion
        # pure PPO arm if none passes, with its same-seed control as a secondary diagnostic.
        learned = [n for n in LEARNED if n in valid]
        pure = (
            max(learned, key=lambda n: scores[n]["time_saved_pct"])
            if learned
            else max(
                LEARNED,
                key=lambda n: (
                    scores[n]["finished"],
                    scores[n]["safe_finishes"],
                    scores[n]["time_saved_pct"] or 0.0,
                ),
            )
        )
        control = "control_" + pure.split("_")[1]
        selection = dict(
            eligible=valid, winner=winner, pure_ppo=pure, matched_control=control, validation=scores
        )
        (out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
        print("Validation selection", winner, "eligible", valid, "pure PPO", pure, flush=True)
        counts = {(n, b): 30 for n in ("incumbent", "final", winner) for b in REAL_BUCKETS}
        for n in ("cruise", pure, control):
            for b in CORE_BUCKETS:
                counts.setdefault((n, b), 10)
        schedule(pool, out, "test", [(n, b, k) for (n, b), k in counts.items()])


if __name__ == "__main__":
    main()
