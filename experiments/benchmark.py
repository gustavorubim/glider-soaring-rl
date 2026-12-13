"""Replay packaged agents on identical tasks; resume only identical benchmark inputs."""

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import platform
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import mean

from profiles import AGENTS, profile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PANELS = (
    "core",
    "stress",
    "general",
    "streets",
    "polar",
    "soundings",
    "familiar",
    "aircraft",
    "null",
)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def launches(panel):
    from overnight.panels import cases

    if panel == "familiar":
        return [
            (label, level, sky, seed + 20_000_000 + 10_000 * block, "standard")
            for block in range(52)
            for label, level, sky, seed in cases("screen")
        ]
    if panel == "aircraft":
        return [
            (label, level, sky, seed + 900_000_000, response)
            for label, level, sky, seed in cases("rank")
            if sky == "reference"
            for response in ("standard", "coupled")
        ]
    return [(*case, "standard") for case in cases(panel)]


def plan(agents, panels, limit):
    jobs = []
    for panel in panels:
        groups = defaultdict(list)
        for condition, level, sky, seed, response in launches(panel):
            groups[condition, level, sky, response].append(seed)
        for (condition, level, sky, response), seeds in groups.items():
            seeds = seeds[:limit]
            for offset in range(0, len(seeds), 8):
                for agent in agents:
                    jobs.append(
                        (panel, condition, level, sky, response, seeds[offset : offset + 8], agent)
                    )
    return jobs


@lru_cache(maxsize=None)
def load_policy(folder):
    from stable_baselines3 import PPO

    return PPO.load(folder / "model.zip", device="cpu"), json.loads(
        (folder / "config.json").read_text()
    )


def score_job(job):
    from overnight.bench import replay

    panel, condition, level, sky, response, seeds, agent = job
    model_file, _, guidance = profile(agent)
    model, config = load_policy(model_file.parent)
    result = replay(
        model,
        config,
        (condition, level, sky, seeds),
        guidance,
        True,
        energy_exchange=response == "coupled",
    )
    if [(r["condition"], r["seed"]) for r in result] != [(condition, seed) for seed in seeds]:
        raise ValueError("the replay returned a different set of starts")
    return [dict(panel=panel, response=response, agent=agent, **row) for row in result]


def one_thread():
    import torch

    torch.set_num_threads(1)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def totals(rows):
    return dict(
        starts=len(rows),
        finishes=sum(r["outcome"] == "finished" for r in rows),
        reserve_finishes=sum(int(r["safe"]) for r in rows),
        landouts=sum(r["outcome"] == "landed_out" for r in rows),
        timeouts=sum(r["outcome"] == "timeout" for r in rows),
        low_s=mean(r["low_s"] for r in rows),
        deadline_cost=mean(r["score_time"] for r in rows),
    )


def collect(out, jobs, agents):
    from overnight.efficiency import shared_efficiency
    from overnight.uncertainty import paired_completion_uncertainty

    rows, groups, conditions = [], defaultdict(dict), defaultdict(list)
    for index, job in enumerate(jobs):
        part = json.loads((out / "parts" / f"{index:05d}.json").read_text())
        panel, condition, _, _, response, seeds, agent = job
        expected = [(panel, condition, seed, response, agent) for seed in seeds]
        actual = [
            (r["panel"], r["condition"], r["seed"], r["response"], r["agent"]) for r in part["rows"]
        ]
        if part["job"] != list(job) or actual != expected:
            raise ValueError("inconsistent saved shard")
        for row in part["rows"]:
            key = (row["panel"], row["agent"], row["response"])
            case = (row["condition"], row["seed"])
            if case in groups[key]:
                raise ValueError("duplicate launch in benchmark")
            groups[key][case] = row
            conditions[(*key, row["condition"])].append(row)
            rows.append(row)
    summary, pairs = [], []
    for (panel, agent, response), keyed in groups.items():
        reference = groups[panel, agents[0], response]
        if keyed.keys() != reference.keys() or any(
            r["fingerprint"] != reference[k]["fingerprint"] for k, r in keyed.items()
        ):
            raise ValueError("physical scenarios differ between agents")
        data = list(keyed.values())
        if panel == "null" and any(r["outcome"] != "landed_out" for r in data):
            raise ValueError("unexpected no-lift control outcome")
        summary.append(dict(panel=panel, agent=agent, response=response, **totals(data)))
        for other in agents:
            if other == agent:
                continue
            left = groups[panel, other, response]
            wins = sum(
                r["outcome"] == "finished" and left[k]["outcome"] != "finished"
                for k, r in keyed.items()
            )
            losses = sum(
                r["outcome"] != "finished" and left[k]["outcome"] == "finished"
                for k, r in keyed.items()
            )
            common = [
                (left[k], r)
                for k, r in keyed.items()
                if left[k]["outcome"] == r["outcome"] == "finished"
            ]
            ratio = mean(b["seconds"] / a["seconds"] for a, b in common) if common else None
            paired = paired_completion_uncertainty(list(left.values()), data)
            pairs.append(
                dict(
                    panel=panel,
                    response=response,
                    agent=agent,
                    reference=other,
                    gains=wins,
                    losses=losses,
                    elapsed_ratio=ratio,
                    paired_sign_p=paired["paired_sign_p"],
                    **shared_efficiency(list(left.values()), data),
                )
            )
    write_csv(out / "flights.csv.gz", rows)
    write_csv(out / "summary.csv", summary)
    if pairs:
        write_csv(out / "pairs.csv", pairs)
    write_csv(
        out / "conditions.csv",
        [
            dict(panel=k[0], agent=k[1], response=k[2], condition=k[3], **totals(v))
            for k, v in conditions.items()
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agents", nargs="+", choices=AGENTS, default=list(AGENTS))
    p.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    p.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument(
        "--limit", type=int, help="smoke test: first N starts per condition and response"
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if (
        a.jobs < 1
        or (a.limit is not None and a.limit < 1)
        or len(set(a.agents)) != len(a.agents)
        or len(set(a.panels)) != len(a.panels)
    ):
        p.error("use positive counts and unique agents and panels")
    jobs = plan(a.agents, a.panels, a.limit)
    sources = (
        sorted((ROOT / "soaring_rl").rglob("*.py"))
        + sorted((ROOT / "experiments").glob("*.py"))
        + sorted((ROOT / "experiments/overnight").glob("*.py"))
        + sorted((ROOT / "soaring_rl/envs/data").glob("*.json"))
    )
    inputs = dict(
        panels=a.panels,
        limit=a.limit,
        agents={
            name: dict(
                model_sha256=file_hash(profile(name)[0]),
                config_sha256=file_hash(profile(name)[1]),
                guidance=profile(name)[2],
            )
            for name in a.agents
        },
        source_hashes={str(f.relative_to(ROOT)): file_hash(f) for f in sources},
        runtime={
            k: importlib.metadata.version(k)
            for k in ("torch", "stable-baselines3", "numpy", "numba", "llvmlite", "gymnasium")
        },
        machine=platform.machine(),
        python=platform.python_version(),
        platform=platform.system(),
    )
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["inputs"] != inputs:
        raise ValueError("inputs changed; use a new output directory")
    if not manifest.exists():
        source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        manifest.write_text(
            json.dumps(
                dict(
                    source_commit=source,
                    inputs=inputs,
                    shards=len(jobs),
                    launches=sum(len(j[-2]) for j in jobs),
                ),
                indent=2,
            )
            + "\n"
        )
    parts = a.out / "parts"
    parts.mkdir(exist_ok=True)
    pending = [(i, j) for i, j in enumerate(jobs) if not (parts / f"{i:05d}.json").exists()]
    from concurrent.futures import as_completed

    with ProcessPoolExecutor(
        a.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=one_thread
    ) as pool:
        futures = {pool.submit(score_job, j): (i, j) for i, j in pending}
        for done, future in enumerate(as_completed(futures), 1):
            i, j = futures[future]
            dest = parts / f"{i:05d}.json"
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(dict(job=j, rows=future.result()), allow_nan=False))
            temp.replace(dest)
            if done % 25 == 0 or done == len(pending):
                print(f"{len(jobs) - len(pending) + done}/{len(jobs)} shards", flush=True)
    collect(a.out, jobs, a.agents)


if __name__ == "__main__":
    main()
