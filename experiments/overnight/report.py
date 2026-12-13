"""Publish a compact run ledger and audit-backed metrics from a local campaign directory."""

import argparse
import csv
import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import measure, read_rows  # noqa: E402


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def command_argument(value, root):
    """Keep RUN relocatable while preserving every literal character of the argument."""
    if value == sys.executable:
        return "python"
    if value == str(root):
        return '"${RUN}"'
    if value.startswith(str(root) + "/"):
        return '"${RUN}"' + shlex.quote(value[len(str(root)) :])
    return shlex.quote(value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    state = json.loads((root / "state.json").read_text()) if (root / "state.json").exists() else {}
    events = [
        json.loads(line)
        for line in (root / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    commands = {
        event["job"]: event
        for event in events
        if event["status"] == "started" and "command" in event
    }
    training = []
    curves = []
    sources = {}
    for checkout in sorted((root / "snapshots").iterdir()):
        if checkout.is_dir():
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
            ).strip()
            sources.setdefault(commit[:7], checkout)

    def clean(s):
        return str(s).replace(str(root), "$RUN").replace(sys.executable, "python")

    auxiliary = []
    ended = {
        (e.get("job"), e.get("pid")): e for e in events if e["status"] in ("finished", "failed")
    }
    failed = []
    for event in events:
        if event["status"] != "started":
            continue
        end = ended.get((event.get("job"), event.get("pid")), {})
        if end.get("status") == "failed":
            failed.append(
                dict(
                    job=event["job"],
                    start_utc=event["utc"],
                    end_utc=end["utc"],
                    exit_code=end.get("exit_code", ""),
                    working_directory=clean(event["cwd"]),
                    command=" ".join(command_argument(v, root) for v in event["command"]),
                )
            )
    write(out / "failed-attempts.csv", failed)
    helpers = {
        "outcome_imitation.py",
        "average.py",
        "outcome_search.py",
        "thermal_choice.py",
        "clearance_teacher.py",
        "whole_flight.py",
        "channel_transfer.py",
        "orbit_departure_trial.py",
    }
    for event in events:
        command = event.get("command", [])
        if event["status"] != "started" or not any(Path(arg).name in helpers for arg in command):
            continue
        terminal = ended.get((event["job"], event["pid"]), {})
        auxiliary.append(
            dict(
                job=event["job"],
                start_utc=event["utc"],
                end_utc=terminal.get("utc", ""),
                status=terminal.get("status", "running"),
                exit_code=terminal.get("exit_code", ""),
                working_directory=clean(event["cwd"]),
                command=" ".join(command_argument(x, root) for x in command),
            )
        )
    write(out / "auxiliary-training-commands.csv", auxiliary)

    for path in sorted((root / "trials").glob("*/seed*/config.json")):
        cfg = json.loads(path.read_text())
        run = cfg["name"]
        seed = cfg["seed"]
        summary = path.parent / "summary.json"
        job = f"{run}-{seed}"
        receipt = commands.get(job, {})
        command = receipt.get("command")
        if command is None:
            log = root / "logs" / (job + ".log")
            first = log.open().readline().strip() if log.exists() else ""
            command = json.loads(first) if first.startswith("[") else shlex.split(first)
        summ = json.loads(summary.read_text()) if summary.exists() else {}
        ev = path.parent / "eval.csv"
        vals = read_rows(ev) if ev.exists() else []
        for x in vals:
            curves.append(
                dict(
                    run=run,
                    seed=seed,
                    steps=x["timesteps"],
                    validation_finishes=round(float(x["success"]) * cfg["eval_episodes"]),
                    validation_n=cfg["eval_episodes"],
                    mean_progress=x["progress"],
                    shaped_return=x.get("ret", ""),
                )
            )
        training.append(
            dict(
                run=run,
                seed=seed,
                source=cfg["commit"],
                status="complete" if summ else "partial",
                target_steps=cfg["timesteps"],
                completed_env_steps=summ.get("timesteps", ""),
                seconds=summ.get("wallclock_s", ""),
                level=cfg["level"],
                profile=cfg.get("sky_profile", "reference"),
                memory=cfg.get("pilot_memory", False),
                init=clean(cfg["init_model"]),
                last_periodic_success=vals[-1]["success"] if vals else "",
                working_directory=clean(receipt.get("cwd") or sources.get(cfg["commit"][:7], "")),
                command=" ".join(command_argument(x, root) for x in command),
            )
        )
    write(out / "training.csv", training)
    write(out / "training-validation.csv", curves)
    scores = []
    for panel in sorted((root / "bench").iterdir()):
        if not panel.is_dir():
            continue
        for path in sorted(panel.glob("*.csv")):
            meta = path.with_suffix(".json")
            if not meta.exists():
                continue
            rows = read_rows(path)
            s = measure(rows)
            scores.append(dict(panel=panel.name, checkpoint=path.stem, **s))
    write(out / "evaluations.csv", scores)
    teaching = []
    for path in sorted(
        path
        for family in ("imitation", "cross_experts", "diversions", "cruise-study", "sparse-rescue")
        for path in (root / family).glob("*/demonstrations.csv")
    ):
        for row in read_rows(path):
            teaching.append(
                dict(
                    family=path.parent.parent.name,
                    training_seed=path.parent.name,
                    scenario_seed=row["seed"],
                    method=row["kind"],
                    outcome=row["outcome"],
                    selected=row["picked"],
                    seconds=row["seconds"],
                    low_s=row["low_s"],
                )
            )
    write(out / "demonstrations.csv", teaching)
    decisions = []
    for path in sorted((root / "thermal-decisions").glob("seed*/decisions.csv")):
        if (path.parent / "decisions.json").exists():
            decisions.extend(dict(training_seed=path.parent.name, **r) for r in read_rows(path))
    write(out / "thermal-decisions.csv", decisions)
    for local, public in (
        ("observed-wind-development.json", "observed-wind-development.json"),
        ("development_guidance_ablation.json", "guidance-ablation.json"),
        ("terminal-clearance-fixed-ranking.json", "terminal-clearance-fixed-ranking.json"),
        ("clearance-recipe-repetitions.json", "clearance-recipe-repetitions.json"),
        ("clearance-cockpit-development.json", "clearance-cockpit-development.json"),
        ("response-training-transfer.json", "response-training-transfer.json"),
        ("response-factors-development.json", "response-factors-development.json"),
        ("static-airframe-development.json", "static-airframe-development.json"),
        ("fixed-sparse-ranking.json", "fixed-sparse-ranking.json"),
        ("sparse-rescue-development.json", "sparse-rescue-development.json"),
        ("static-airframe-training.json", "static-airframe-training.json"),
        ("action-channel-development.json", "action-channel-development.json"),
        ("terminal-clearance-development.json", "terminal-clearance-development.json"),
        ("instrument-availability.json", "instrument-availability.json"),
        ("cloudless-development.json", "cloudless-development.json"),
        ("matched-wind-validation.json", "matched-wind-validation.json"),
        ("extra-standalone-development.json", "additional-standalone-pilots.json"),
        ("cruise-teacher-outcomes.json", "cruise-teacher-outcomes.json"),
        ("actor-anchor-development.json", "actor-anchor-development.json"),
        ("whole-flight-development.json", "whole-flight-development.json"),
        ("tail-clearance-development.json", "tail-clearance-development.json"),
        ("safe-clock-development.json", "safe-clock-development.json"),
        ("diversion-fixed-validation.json", "diversion-fixed-validation.json"),
        ("altimeter-sensitivity.json", "altimeter-sensitivity.json"),
        ("orbit-exit-development.json", "orbit-exit-development.json"),
        ("group-curriculum-development.json", "group-curriculum-development.json"),
        ("altimeter-training-development.json", "altimeter-training-development.json"),
        ("exposure-credit-development.json", "exposure-credit-development.json"),
        ("clock-curriculum-development.json", "clock-curriculum-development.json"),
    ):
        if (root / local).exists():
            (out / public).write_text((root / local).read_text())
    from overnight.lab import digest

    for folder, summary, output in (
        ("static-airframe", "static-airframe-development.json", "static-airframe-episodes.csv"),
        ("response-factors", "response-factors-development.json", "response-factors-episodes.csv"),
        ("response-training", "response-training-transfer.json", "response-training-episodes.csv"),
    ):
        if not (root / summary).exists():
            continue
        flights = []
        for path in sorted((root / folder).glob("*.csv")):
            meta = path.with_suffix(".json")
            if not meta.is_file():
                continue
            receipt = json.loads(meta.read_text())
            if receipt["result_sha256"] != digest(path):
                raise ValueError("aircraft sensitivity flight records changed")
            flights.extend(dict(policy=path.stem, **row) for row in read_rows(path))
        write(out / output, flights)
    blend = {
        p.parent.name: json.loads(p.read_text())
        for p in sorted((root / "clearance-teacher").glob("seed*/teacher.json"))
    }
    if blend:
        (out / "clearance-teacher-results.json").write_text(json.dumps(blend, indent=2) + "\n")
    controls = []
    for path in sorted((root / "scripted-pilots").glob("*/scores.json")):
        controls.extend(
            dict(panel=path.parent.name, **flight)
            for flight in read_rows(path.with_name("episodes.csv"))
        )
    write(out / "scripted-controls.csv", controls)
    # Keep the current snapshot finite and self-contained, without copying local command paths or weights.
    selected = state.get("locked", {})
    status = dict(
        recorded_utc=datetime.now(timezone.utc).isoformat(),
        phase=state.get("phase", "initial screening"),
        completed_waves=state.get("generation", 0),
        training_runs=len(training),
        completed_training=sum(x["status"] == "complete" for x in training),
        completed_ppo_env_steps=sum(
            int(x["completed_env_steps"]) for x in training if x["status"] == "complete"
        ),
        completed_training_run_seconds=sum(
            float(x["seconds"]) for x in training if x["status"] == "complete"
        ),
        completed_training_seeds=len({x["seed"] for x in training if x["status"] == "complete"}),
        scored_panels=len(scores),
        ranking=state.get("rank", {}),
        confirmation=state.get("confirmation", {}),
        final=state.get("final", {}),
        locked_name=selected.get("candidate", {}).get("name"),
        locked_eligible=selected.get("eligible"),
    )
    (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    if state.get("rank"):
        from overnight.rank_tradeoffs import publish

        publish(root, out, EXP.parent / "docs/media/overnight_general/ranked-policies.png")
    print(
        f"{status['phase']}: {status['completed_training']}/{len(training)} training jobs complete, {len(scores)} scored evaluations"
    )


if __name__ == "__main__":
    main()
