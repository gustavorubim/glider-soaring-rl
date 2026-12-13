"""Durable job execution and paired, outcome-only selection for the overnight study."""

import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from overnight.panels import cases

LOCK = threading.Lock()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def event(root, status, **fields):
    record = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), status=status, **fields)
    with LOCK, (root / "events.jsonl").open("a") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")
    return record


def execute(root, name, command, cwd, pass_fds=()):
    (root / "logs").mkdir(exist_ok=True)
    path = root / "logs" / (name + ".log")
    with path.open("a") as f:
        f.write(json.dumps(command) + "\n")
        f.flush()
        p = subprocess.Popen(
            command, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, pass_fds=pass_fds
        )
        event(root, "started", job=name, pid=p.pid, command=command, cwd=str(cwd))
        rc = p.wait()
        event(root, "finished" if rc == 0 else "failed", job=name, pid=p.pid, exit_code=rc)
        if rc:
            raise RuntimeError(f"{name} exited {rc}: {path}")


def candidate(name, model, config):
    return dict(
        name=name,
        model=str(model),
        config=str(config),
        sha256=digest(model),
        config_sha256=digest(config),
    )


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def score(
    root,
    engine,
    cand,
    panel,
    shift=0,
    neutral=False,
    condition=None,
    offset=0,
    count=None,
    mode="route",
):
    tag = panel + (f"-{shift}" if shift else "") + ("-neutral" if neutral else "")
    if mode != "route":
        tag += "-" + mode
    if condition:
        tag += f"-{condition.replace(':', '_').replace('@', '-')}-{offset}-{count}"
    target = root / "bench" / tag / (cand["name"] + ".csv")
    meta = target.with_suffix(".json")
    identity = dict(
        model=cand["sha256"],
        config=cand["config_sha256"],
        engine=str(engine),
        panel=panel,
        shift=shift,
        neutral=neutral,
        condition=condition,
        offset=offset,
        count=count,
    )
    if meta.exists() and target.exists():
        old = json.loads(meta.read_text())
        if old["identity"] == identity and old["result_sha256"] == digest(target):
            return read_rows(target)
        raise RuntimeError(f"Conflicting cached evaluation: {target}")
    cmd = [
        sys.executable,
        str(engine / "experiments/overnight/bench.py"),
        "--model",
        cand["model"],
        "--config",
        cand["config"],
        "--out",
        str(target),
        "--panel",
        panel,
        "--seed-shift",
        str(shift),
    ]
    cmd += ["--mode", mode]
    if neutral:
        cmd += ["--neutral"]
    if condition:
        cmd += ["--condition", condition, "--offset", str(offset), "--count", str(count)]
    execute(root, f"{tag}-{cand['name']}", cmd, engine)
    rows = read_rows(target)
    groups = {}
    for label, _, _, seed in cases(panel):
        if not condition or condition == label:
            groups.setdefault(label, []).append(seed + shift)
    expected = {
        (label, seed)
        for label, seeds in groups.items()
        for seed in seeds[offset : None if count is None else offset + count]
    }
    observed = {(r["condition"], int(r["seed"])) for r in rows}
    if len(rows) != len(expected) or observed != expected:
        raise ValueError(f"incomplete panel {target}")
    save(meta, dict(identity=identity, result_sha256=digest(target), episodes=len(rows)))
    return rows


def batch_score(root, engine, candidates, panel, jobs, shift=0):
    unique = {c["name"]: c for c in candidates}

    def task(c):
        try:
            return c["name"], score(root, engine, c, panel, shift)
        except Exception as error:
            event(root, "evaluation_error", job=c["name"], panel=panel, message=str(error))
            return c["name"], None

    with ThreadPoolExecutor(jobs) as pool:
        return {n: r for n, r in pool.map(task, unique.values()) if r is not None}


def measure(rows):
    n = len(rows)
    return dict(
        n=n,
        finished=sum(r["outcome"] == "finished" for r in rows),
        safe=sum(int(r["safe"]) for r in rows),
        landouts=sum(r["outcome"] == "landed_out" for r in rows),
        timeouts=sum(r["outcome"] == "timeout" for r in rows),
        low_s=mean(float(r["low_s"]) for r in rows),
        cost=mean(float(r["score_time"]) for r in rows),
        reserve_deadline_cost=mean(float(r["score_time"]) if int(r["safe"]) else 1.0 for r in rows),
        progress=mean(float(r["progress"]) for r in rows),
        max_cl=max(float(r["max_cl"]) for r in rows),
        max_energy_error=max(
            (float(r["energy_error"]) for r in rows if r["energy_error"]), default=0.0
        ),
    )


def paired(ref, rows):
    left = {(r["condition"], r["seed"]): r for r in ref}
    right = {(r["condition"], r["seed"]): r for r in rows}
    if left.keys() != right.keys() or len(left) != len(ref) or len(right) != len(rows):
        raise ValueError("unpaired sample")
    pairs = [(left[k], right[k]) for k in left]
    if any(a["fingerprint"] != b["fingerprint"] for a, b in pairs):
        raise ValueError("different physical scenarios")
    common = [(a, b) for a, b in pairs if a["outcome"] == b["outcome"] == "finished"]
    wins = sum(a["outcome"] != "finished" and b["outcome"] == "finished" for a, b in pairs)
    loss = sum(a["outcome"] == "finished" and b["outcome"] != "finished" for a, b in pairs)
    return dict(
        wins=wins,
        losses=loss,
        common=len(common),
        elapsed_ratio=mean(float(b["seconds"]) / float(a["seconds"]) for a, b in common)
        if common
        else None,
        circle_minutes_delta=mean(
            (float(b["circle_s"]) - float(a["circle_s"])) / 60 for a, b in common
        )
        if common
        else None,
    )


def gate(ref, rows):
    a, b = measure(ref), measure(rows)
    delta = paired(ref, rows)
    # Compare absolute low exposure per launch. A faster flight alone can increase a percentage.
    return (
        b["finished"] > a["finished"]
        and b["landouts"] <= a["landouts"]
        and b["safe"] >= a["safe"]
        and b["low_s"] <= a["low_s"] * 1.05 + 1.0
        and b["cost"] <= a["cost"] + 0.01
        and delta["elapsed_ratio"] is not None
        and delta["elapsed_ratio"] <= 1.05
    )


def ordering(rows):
    s = measure(rows)
    return s["finished"], s["safe"], -s["landouts"], -s["cost"], -s["low_s"]


def train(root, engine, name, seed, parent, level, profile, options, steps=500000):
    locks = root / "locks"
    locks.mkdir(exist_ok=True)
    with (locks / f"{name}-{seed}.lock").open("a") as lock:
        # The process inherits this lock. A restarted supervisor waits for a live
        # training process before examining or moving a partial output directory.
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _train(
            root, engine, name, seed, parent, level, profile, options, steps, lock.fileno()
        )


def _train(root, engine, name, seed, parent, level, profile, options, steps, fd):
    folder = root / "trials" / name / f"seed{seed}"
    if folder.exists() and not (folder / "summary.json").exists():
        # A partial job is retained with its logs and checkpoints for diagnosis.
        folder.rename(folder.with_name(folder.name + ".partial-" + str(time.time_ns())))
    if not (folder / "summary.json").exists():
        args = "--algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map --wind-frame course --energy-ld 34 --energy-wind --phi-cap 0 --ent-coef 0 --n-epochs 8 --n-steps 2048 --clip-range 0.2 --target-kl 0.015 --eval-level night:ordinary --eval-every 125000 --eval-episodes 2 --eval-seed-base 25000 --save-evals --threads 1".split()
        cmd = [
            sys.executable,
            "-u",
            "experiments/run.py",
            "--name",
            name,
            "--seed",
            str(seed),
            "--out",
            str(root / "trials"),
            *args,
            "--level",
            "night:" + level,
            "--sky-profile",
            profile,
            "--init-model",
            parent["model"],
            "--timesteps",
            str(steps),
            *options,
        ]
        execute(root, f"{name}-{seed}", cmd, engine, pass_fds=(fd,))
    return [
        candidate(
            f"{name}.s{seed}.k{k}", folder / "ckpt" / f"model_{k}.zip", folder / "config.json"
        )
        for k in sorted({125000, steps})
        if (folder / "ckpt" / f"model_{k}.zip").exists()
    ]
