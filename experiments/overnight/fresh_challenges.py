"""Verify the fresh 24-course blocks flown after lock throughout the overnight window."""

import json
from datetime import datetime

from overnight.lab import digest, measure, read_rows
from overnight.panels import cases
from overnight.source_revisions import verified_checkout


def verified_flights(root, pilots, count):
    if count < 1:
        raise ValueError("expected at least one completed fresh challenge block")
    engine = verified_checkout(root, "audit_v1")
    lock_time = datetime.fromisoformat(json.loads((root / "locked.json").read_text())["utc"])
    starts = {}
    with (root / "events.jsonl").open() as f:
        for line in f:
            event = json.loads(line)
            if event.get("status") == "started" and event.get("command"):
                starts.setdefault(event["job"], []).append(event)
    groups = {p["name"]: [] for p in pilots}
    seen = set()
    for index in range(count):
        shift = 20_000_000 + 10_000 * index
        expected = [(label, str(seed + shift)) for label, _, _, seed in cases("screen")]
        if any(seed in seen for _, seed in expected) or len(set(expected)) != len(expected):
            raise ValueError("overlapping fresh challenge starts")
        seen.update(seed for _, seed in expected)
        summary = json.loads((root / "challenges" / f"{index:03d}.json").read_text())["scores"]
        for pilot in pilots:
            name = pilot["name"]
            tag = f"screen-{shift}"
            path = root / "bench" / tag / (name + ".csv")
            meta = json.loads(path.with_suffix(".json").read_text())
            identity = dict(
                model=pilot["sha256"],
                config=pilot["config_sha256"],
                engine=str(engine),
                panel="screen",
                shift=shift,
                neutral=False,
                condition=None,
                offset=0,
                count=None,
            )
            if (
                meta["identity"] != identity
                or meta["result_sha256"] != digest(path)
                or meta["episodes"] != len(expected)
            ):
                raise ValueError(f"fresh challenge identity mismatch at {path}")
            rows = read_rows(path)
            if [(q["condition"], q["seed"]) for q in rows] != expected:
                raise ValueError(f"wrong fresh challenge start sequence at {path}")
            logs = (root / "logs" / (tag + "-" + name + ".log")).read_text().splitlines()
            cmd = next(
                (json.loads(line) for line in reversed(logs[:-1]) if line.startswith('["')), None
            )
            args = [
                str(engine / "experiments/overnight/bench.py"),
                "--model",
                pilot["model"],
                "--config",
                pilot["config"],
                "--out",
                str(path),
                "--panel",
                "screen",
                "--seed-shift",
                str(shift),
                "--mode",
                "route",
            ]
            events = starts.get(tag + "-" + name, [])
            if (
                not events
                or any(
                    datetime.fromisoformat(e["utc"].replace("Z", "+00:00")) < lock_time
                    for e in events
                )
                or events[-1]["command"] != cmd
                or events[-1]["cwd"] != str(engine)
            ):
                raise ValueError(
                    f"fresh challenge launch receipt missing or predates the lock at {path}"
                )
            scored = measure(rows)
            receipt = json.loads(logs[-1])
            if (
                not cmd
                or cmd[1:] != args
                or receipt
                != dict(
                    episodes=len(rows),
                    finished=scored["finished"],
                    model=pilot["sha256"],
                    panel="screen",
                )
                or any(v != summary[name][k] for k, v in scored.items() if k in summary[name])
            ):
                raise ValueError(f"fresh challenge execution or score mismatch at {path}")
            groups[name].extend(dict(block=index, **q) for q in rows)
    return groups
