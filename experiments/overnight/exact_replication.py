"""Check every saved training option of the locked replications and reproduce any mismatch."""

import argparse
import fcntl
import json
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import candidate, digest, execute, save, score  # noqa: E402

# These fields affect logging, evaluation, identity, or the alternative random initialization.
IGNORE = {
    "name",
    "out",
    "seed",
    "timesteps",
    "eval_every",
    "eval_episodes",
    "eval_seed_base",
    "eval_level",
    "save_evals",
    "save_trajectories",
    "commit",
    "dirty_tree",
    "level_config",
    "torch",
    "cpu_count",
    "init_model",
    "bc_demos",
}


def source_for(root, cfg):
    for src in (root / "snapshots").iterdir():
        if src.is_dir() and subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=src, text=True
        ).strip().startswith(cfg["commit"]):
            return src
    raise ValueError("training checkout missing")


def differences(root, original, repeat):
    keys = (original.keys() | repeat.keys()) - IGNORE
    mismatch = {
        k: [original.get(k), repeat.get(k)]
        for k in sorted(keys)
        if original.get(k) != repeat.get(k)
    }
    for cfg in (original, repeat):
        if cfg.get("bc_reg", 0):
            raise ValueError(
                "BC regularization data must also be checked before accepting replication"
            )
    a, b = (Path(cfg["init_model"]) for cfg in (original, repeat))
    if not a.is_absolute():
        a = source_for(root, original) / a
    if not b.is_absolute():
        b = source_for(root, repeat) / b
    if digest(a) != digest(b):
        mismatch["parent_sha256"] = [digest(a), digest(b)]
    if original["commit"] != repeat["commit"]:
        mismatch["source_commit"] = [original["commit"], repeat["commit"]]
    return mismatch


def replay_training(root, engine, selected, jobs=2):
    """Repeat the recorded training invocation, including every optimizer and reward option."""
    conf = json.loads(Path(selected["config"]).read_text())
    job = f"{conf['name']}-{conf['seed']}"
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    commands = [e["command"] for e in events if e["status"] == "started" and e.get("job") == job]
    if commands:
        cmd = commands[-1]
    else:
        line = (root / "logs" / (job + ".log")).open().readline().strip()
        cmd = json.loads(line) if line.startswith("[") else shlex.split(line)
    if not any(w.endswith("experiments/run.py") for w in cmd):
        raise ValueError("unrecognized training receipt")
    src = source_for(root, conf)
    step = int(Path(selected["model"]).stem.split("_")[-1])

    def fit(seed):
        name = "exact_locked_replication"
        folder = root / "trials" / name / f"seed{seed}"
        locks = root / "locks"
        locks.mkdir(exist_ok=True)
        with (locks / f"{name}-{seed}.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if folder.exists() and not (folder / "summary.json").exists():
                folder.rename(folder.with_name(folder.name + f".partial-{time.time_ns()}"))
            if not (folder / "summary.json").exists():
                args = [*cmd, "--seed", str(seed), "--name", name, "--out", str(root / "trials")]
                execute(root, f"{name}-{seed}", args, src, pass_fds=(handle.fileno(),))
            rep = candidate(
                f"{name}.s{seed}.k{step}",
                folder / "ckpt" / f"model_{step}.zip",
                folder / "config.json",
            )
            if differences(root, conf, json.loads(Path(rep["config"]).read_text())):
                raise ValueError("exact replication still mismatched")
            score(root, engine, rep, "rank")
            return rep

    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(fit, (18001, 18002)))


def exact(root, engine, selected):
    originals = json.loads((root / "replications.json").read_text())
    conf = json.loads(Path(selected["config"]).read_text())
    errors = {
        x["name"]: differences(root, conf, json.loads(Path(x["config"]).read_text()))
        for x in originals
    }
    if not any(errors.values()):
        return dict(exact=originals, source="original replications verified", differences=errors)
    matched = replay_training(root, engine, selected)
    return dict(exact=matched, source="replayed complete original commands", differences=errors)


def verify(root):
    with (root / "exact-replication.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dest = root / "verified_replications.json"
        if dest.exists():
            return json.loads(dest.read_text())
        selected = json.loads((root / "locked.json").read_text())["candidate"]
        report = exact(root, root / "snapshots/audit_v1", selected)
        report["locked_sha256"] = selected["sha256"]
        save(dest, report)
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    r = a.root.resolve()
    while a.wait and not (r / "replications.json").exists():
        if (r / "STOP").exists():
            sys.exit(0)
        time.sleep(20)
    print(verify(r)["source"])
