"""Monitor bounded campaign ownership and retain evidence of integrity errors."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MARKERS = (
    "independent endpoint mismatch",
    "ordered turnpoint mismatch",
    "lift envelope exceeded",
    "total-energy budget mismatch",
    "invalid action or episode clock",
    "non-finite policy",
    "ground displacement inconsistent",
    "airspeed change exceeds",
    "heading change inconsistent",
    "neutral-reward divergence",
    "reward intervention changed",
    "policy outcome changed when reward hidden",
)


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # Kernel reports a process exists, even if signalling is restricted.


def save(path, obj):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    own = (root / "health.lock").open("a")
    fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = {}
    recoveries = read_json(root / "recoveries.json", [])
    while not (root / "STOP").exists():
        state = read_json(root / "state.json", {})
        heartbeat = read_json(root / "heartbeat.json", {})
        pid = heartbeat.get("pid")
        events = []
        for line in (root / "events.jsonl").read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # next pass catches a partially flushed append
        active = {}
        for e in events:
            if e["status"] == "started":
                active[e["job"]] = e["pid"]
            if e["status"] in ("finished", "failed"):
                active.pop(e["job"], None)
        active = {j: p for j, p in active.items() if alive(p)}
        for log in (root / "logs").glob("*.log"):
            stat = log.stat()
            if previous.get(log) == stat.st_size:
                continue
            previous[log] = stat.st_size
            with log.open("rb") as f:
                if stat.st_size > 12000:
                    f.seek(-12000, 2)
                tail = f.read().decode(errors="replace")
            violations = [x for x in MARKERS if x in tail and "Traceback" in tail]
            if violations:
                out = root / "integrity-alerts"
                out.mkdir(exist_ok=True)
                save(
                    out / (log.stem + ".json"),
                    dict(job=log.stem, signatures=violations, log=log.name),
                )
        completed = state.get("phase") == "overnight computation finished"
        with (root / "supervisor.lock").open("a") as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = False
            except BlockingIOError:
                locked = True
        status = dict(
            epoch=time.time(),
            phase=state.get("phase"),
            generation=state.get("generation"),
            supervisor_pid=pid,
            supervisor_exists=bool(pid and alive(pid)),
            kernel_lock_held=locked,
            live_event_jobs=active,
            completed=completed,
            integrity_alerts=len(list((root / "integrity-alerts").glob("*.json"))),
        )
        save(root / "health.json", status)
        if completed:
            return
        # A stale heartbeat or slow job is not evidence of termination.
        if not locked and pid and not alive(pid):
            # Let any child from the interrupted training/screening phase drain.
            orphan = [
                j
                for j in active
                if j.startswith(
                    ("g0", "g1", "rank-", "screen-", "confirm-", "core-", "stress-", "general-")
                )
            ]
            if not orphan:
                phase = (state.get("generation"), state.get("phase"))
                same = [x for x in recoveries if tuple(x["phase"]) == phase]
                if len(same) >= 2:
                    save(
                        root / "needs_attention.json",
                        dict(phase=phase, reason="repeated terminal supervisor failure"),
                    )
                else:
                    cmd = [
                        sys.executable,
                        "-u",
                        str(root / "snapshots/supervisor_v1/experiments/overnight/campaign.py"),
                        "--root",
                        str(root),
                        "--engine",
                        str(root / "snapshots/audit_v1"),
                        "--trainer",
                        str(root / "snapshots/learn_v2"),
                        "--jobs",
                        "8",
                        "--search-until",
                        "2026-12-13T09:38:00+00:00",
                        "--until",
                        "2026-12-13T12:00:00+00:00",
                    ]
                    with (root / "logs/supervisor.log").open("a") as log:
                        proc = subprocess.Popen(cmd, stdout=log, stderr=log)
                    recoveries.append(dict(phase=phase, epoch=time.time(), pid=proc.pid))
                    save(root / "recoveries.json", recoveries)
        time.sleep(30)


if __name__ == "__main__":
    main()
