"""Publish a compact run ledger and audit-backed metrics from a local campaign directory."""

import argparse
import csv
import json
import shlex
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
        event["job"]: event["command"]
        for event in events
        if event["status"] == "started" and "command" in event
    }
    training = []
    curves = []

    def clean(s):
        return str(s).replace(str(root), "$RUN").replace(sys.executable, "python")

    for path in sorted((root / "trials").glob("*/seed*/config.json")):
        cfg = json.loads(path.read_text())
        run = cfg["name"]
        seed = cfg["seed"]
        summary = path.parent / "summary.json"
        job = f"{run}-{seed}"
        command = commands.get(job)
        if command is None:
            log = root / "logs" / (job + ".log")
            first = log.open().readline().strip() if log.exists() else ""
            command = shlex.split(first) if first and not first.startswith("[") else []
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
                command=" ".join(shlex.quote(clean(x)) for x in command),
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
        for family in ("imitation", "cross_experts", "diversions")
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
    ):
        if (root / local).exists():
            (out / public).write_text((root / local).read_text())
    # Keep the current snapshot finite and self-contained, without copying local command paths or weights.
    selected = state.get("locked", {})
    status = dict(
        recorded_utc=datetime.now(timezone.utc).isoformat(),
        phase=state.get("phase", "initial screening"),
        completed_waves=state.get("generation", 0),
        training_runs=len(training),
        completed_training=sum(x["status"] == "complete" for x in training),
        scored_panels=len(scores),
        ranking=state.get("rank", {}),
        confirmation=state.get("confirmation", {}),
        final=state.get("final", {}),
        locked_name=selected.get("candidate", {}).get("name"),
        locked_eligible=selected.get("eligible"),
    )
    (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(
        f"{status['phase']}: {status['completed_training']}/{len(training)} training jobs complete, {len(scores)} scored evaluations"
    )


if __name__ == "__main__":
    main()
