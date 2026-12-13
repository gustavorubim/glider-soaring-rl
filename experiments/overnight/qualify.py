"""Verify a locked campaign against complete paired test panels and package its evidence."""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import digest, gate, measure, paired, read_rows, save  # noqa: E402
from overnight.panels import cases  # noqa: E402
from overnight.source_revisions import PANEL_ENGINES, REVISIONS, verified_scorer  # noqa: E402


def scoring_revisions():
    return {
        panel: dict(checkout=name, commit=REVISIONS[name]) for panel, name in PANEL_ENGINES.items()
    }


def checked_chunk(command, receipt, identity, archive, candidate, panel, engine, rows, seeds):
    def argument(key, default=None):
        return command[command.index(key) + 1] if key in command else default

    offset, count = int(identity["offset"]), int(identity["count"])
    expected = [str(s) for s in seeds[offset : offset + count]]
    exact_args = {
        "--mode": "route",
        "--panel": panel,
        "--model": candidate["model"],
        "--config": candidate["config"],
        "--out": str(archive),
        "--condition": identity["condition"],
        "--offset": str(offset),
        "--count": str(count),
    }
    if (
        identity["engine"] != str(engine)
        or str(engine / "experiments/overnight/bench.py") not in command
        or any(argument(k) != v for k, v in exact_args.items())
        or argument("--seed-shift", "0") != "0"
        or "--neutral" in command
    ):
        raise ValueError(f"scoring command differs from registered panel at {archive}")
    if (
        offset < 0
        or count <= 0
        or len(expected) != count
        or len(rows) != count
        or [r["seed"] for r in rows] != expected
        or any(r["condition"] != identity["condition"] for r in rows)
    ):
        raise ValueError(
            f"flight records differ from declared condition or seed slice at {archive}"
        )
    if (
        receipt.get("model") != candidate["sha256"]
        or receipt.get("panel") != panel
        or receipt.get("episodes") != count
        or receipt.get("finished") != sum(r["outcome"] == "finished" for r in rows)
    ):
        raise ValueError(f"execution receipt differs from physical rows at {archive}")


def table(root, panel, cand):
    engine = verified_scorer(root, panel)
    groups = {}
    for condition, _, _, seed in cases(panel):
        groups.setdefault(condition, []).append(seed)
    rows = []
    for meta in sorted((root / "bench").glob(f"{panel}-*/{cand['name']}.json")):
        m = json.loads(meta.read_text())
        identity = m["identity"]
        condition = identity.get("condition")
        if (
            identity["panel"] != panel
            or not condition
            or identity.get("neutral")
            or identity.get("shift", 0) != 0
        ):
            continue
        slug = condition.replace(":", "_").replace("@", "-")
        if meta.parent.name != f"{panel}-{slug}-{identity['offset']}-{identity['count']}":
            continue
        actual = meta.with_suffix(".csv")
        if (
            condition not in groups
            or identity["model"] != cand["sha256"]
            or identity["config"] != cand["config_sha256"]
            or digest(actual) != m["result_sha256"]
            or m["episodes"] != identity["count"]
        ):
            raise ValueError(f"input or result identity mismatch at {meta}")
        log = (
            (root / "logs" / (meta.parent.name + "-" + cand["name"] + ".log"))
            .read_text()
            .splitlines()
        )
        command = next(
            (json.loads(line) for line in reversed(log[:-1]) if line.startswith('["')), None
        )
        if not command:
            raise ValueError(f"no execution command for {actual}")
        chunk = read_rows(actual)
        checked_chunk(
            command,
            json.loads(log[-1]),
            identity,
            actual,
            cand,
            panel,
            engine,
            chunk,
            groups[condition],
        )
        rows.extend(chunk)
    expected = {(label, str(seed)) for label, seeds in groups.items() for seed in seeds}
    if len(rows) != len(expected) or {(r["condition"], r["seed"]) for r in rows} != expected:
        raise ValueError(f"incomplete or repeated sealed tasks in {panel}, {cand['name']}")
    return sorted(rows, key=lambda r: (r["condition"], int(r["seed"])))


def compare(reference, rows):
    from overnight.efficiency import shared_efficiency

    stats = paired(reference, rows)
    stats["shared_flight_efficiency"] = shared_efficiency(reference, rows)
    from overnight.uncertainty import paired_completion_uncertainty

    stats.update(paired_completion_uncertainty(reference, rows))
    stats["gate"] = gate(reference, rows)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    state = json.loads((root / "state.json").read_text())
    locked = json.loads((root / "locked.json").read_text())
    if state["phase"] != "overnight computation finished" or state["locked"] != locked:
        raise ValueError("campaign is still running")
    refs = [state["registry"][n] for n in ("cap", "warm")]
    pick = locked["candidate"]
    all_c = refs + [pick]
    for c in all_c:
        if digest(c["model"]) != c["sha256"] or digest(c["config"]) != c["config_sha256"]:
            raise ValueError("checkpoint changed")
    from overnight.provenance import verify_training

    provenance = verify_training(root, pick)
    required = (
        "street_challenge.json",
        "polar_challenge.json",
        "sounding_challenge.json",
        "integrity_challenge.json",
        "replications.json",
    )
    for name in required:
        if not (root / name).exists():
            raise ValueError(f"missing {name}")
    import run

    from overnight.course_geometry import geometry
    from soaring_rl.envs.task_generator import build_task

    geometries = []
    all_rows = []
    report = {}
    by_condition = []
    for panel in ("core", "stress", "general", "streets", "polar", "soundings"):
        data = {c["name"]: table(root, panel, c) for c in all_c}
        from overnight.figures import draw

        draw(
            data,
            ["Capped PPO", "Warm start", "Locked candidate"],
            f"{panel.capitalize()} flights completed",
            EXP.parent / "docs/media/overnight_general" / (panel + ".png"),
        )
        rr = data[pick["name"]]
        specs = {(label, str(seed)): level for label, level, _, seed in cases(panel)}
        clean_ids = set()
        for x in rr:
            key = (x["condition"], x["seed"])
            sampler = run.level_cfg(specs[key])["task_sampler"]
            sampled = sampler(np.random.default_rng(int(x["seed"])))
            geom = geometry(build_task(sampled["turnpoints"]))
            if abs(geom["km"] - float(x["km"])) > 1e-8:
                raise ValueError("independent course-length reconstruction differs")
            geometries.append(dict(panel=panel, condition=key[0], seed=key[1], **geom))
            if geom["overlapping_pairs"] == 0:
                clean_ids.add(key)
        report[panel] = dict(
            scores={name: measure(rows) for name, rows in data.items()},
            paired={ref["name"]: compare(data[ref["name"]], rr) for ref in refs},
        )
        clean = {
            n: [x for x in rows if (x["condition"], x["seed"]) in clean_ids]
            for n, rows in data.items()
        }
        report[panel]["geometry_sensitivity"] = {
            n: measure(rows) if rows else {"n": 0} for n, rows in clean.items()
        }
        report[panel]["overlap_free_courses"] = len(clean_ids)
        if panel in ("core", "general") and clean_ids:
            report[panel]["overlap_free_paired"] = {
                ref["name"]: compare(clean[ref["name"]], clean[pick["name"]]) for ref in refs
            }
        for name, rows in data.items():
            for r in rows:
                all_rows.append(dict(panel=panel, policy=name, **r))
            for condition in sorted({r["condition"] for r in rows}):
                by_condition.append(
                    dict(
                        panel=panel,
                        policy=name,
                        condition=condition,
                        **measure([r for r in rows if r["condition"] == condition]),
                    )
                )

    def write(name, rs):
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for row in rs for k in row)), lineterminator="\n"
            )
            w.writeheader()
            w.writerows(rs)

    write("sealed-episodes.csv", all_rows)
    write("conditions.csv", by_condition)
    write("sealed-geometry.csv", geometries)
    integrity = json.loads((root / "integrity_challenge.json").read_text())
    for c in all_c:
        checks = integrity[c["name"]]
        if (
            checks["no_lift"]["landouts"] != 12
            or checks["neutral_matches"] != 24
            or checks["kinematics"]["max_energy_error"] > 1e-6
        ):
            raise ValueError("independent integrity check failed")
    # Inspect raw logs for the selected policy in addition to the independent alert registry.
    alerts = [x.name for x in (root / "integrity-alerts").glob("*.json")]
    flags = []
    diagnostic_errors = []
    for log in (root / "logs").glob("*" + pick["name"] + "*.log"):
        txt = log.read_text(errors="replace")
        if "Traceback" in txt:
            from overnight.health import MARKERS

            if any(signature in txt for signature in MARKERS):
                flags.append(log.name)
            else:
                diagnostic_errors.append(log.name)
    gates = all(
        report[panel]["paired"][ref["name"]]["gate"]
        for panel in ("core", "general")
        for ref in refs
    )
    confidence = all(
        report[panel]["paired"][ref["name"]]["paired_sign_p"] < 0.05
        for panel in ("core", "general")
        for ref in refs
    )
    external = {}
    for variant, filename in (
        ("streets", "street_challenge.json"),
        ("polar", "polar_challenge.json"),
        ("sonde_test", "sounding_challenge.json"),
    ):
        stats = json.loads((root / filename).read_text())[variant]
        a, b = stats["cap"], stats[pick["name"]]
        external[variant] = dict(
            finished_delta=b["finished"] - a["finished"],
            landout_delta=b["landouts"] - a["landouts"],
            acceptable=b["finished"] >= a["finished"] and b["landouts"] <= a["landouts"],
        )
    qualification = dict(
        locked_name=pick["name"],
        model_sha256=pick["sha256"],
        confirmation_eligible=locked["eligible"],
        primary_gates=gates,
        extra_domains=external,
        paired_sign_evidence=confidence,
        integrity_alerts=alerts,
        selected_failed_logs=flags,
        other_diagnostic_errors=diagnostic_errors,
        tag="qualified for review"
        if locked["eligible"]
        and gates
        and confidence
        and all(v["acceptable"] for v in external.values())
        and not alerts
        and not flags
        else "research candidate only",
    )
    from overnight.exact_replication import verify

    verified = verify(root)
    if verified["locked_sha256"] != pick["sha256"]:
        raise ValueError("replication report refers to a different lock")
    repeats = verified["exact"]
    repeat_stats = {}
    for c in repeats:
        rows = read_rows(root / "bench/rank" / (c["name"] + ".csv"))
        repeat_stats[c["name"]] = dict(model_sha256=c["sha256"], **measure(rows))
    from overnight.fresh_challenges import verified_flights

    blocks = state["challenge_blocks"]
    fresh = verified_flights(root, all_c, blocks)
    extra = {}
    for c in all_c:
        stats = measure(fresh[c["name"]])
        extra[c["name"]] = dict(
            blocks=blocks,
            episodes=stats["n"],
            finished=stats["finished"],
            safe=stats["safe"],
            landouts=stats["landouts"],
            mean_cost=stats["cost"],
        )
    fresh_summary = dict(
        blocks=blocks,
        scores={name: measure(records) for name, records in fresh.items()},
        candidate_vs_reference={
            ref["name"]: compare(fresh[ref["name"]], fresh[pick["name"]]) for ref in refs
        },
    )
    save(out / "fresh-challenges.json", fresh_summary)
    write(
        "fresh-challenge-episodes.csv",
        [dict(policy=name, **row) for name, rs in fresh.items() for row in rs],
    )
    save(
        out / "qualification.json",
        dict(
            decision=qualification,
            provenance=provenance,
            scoring_revisions=scoring_revisions(),
            panels=report,
            independent_integrity=integrity,
            replication_rank=repeat_stats,
            replication_procedure=verified["source"],
            standalone=state["standalone_policy"],
            fresh_challenges=extra,
        ),
    )
    if not alerts and not flags:
        model_dir = EXP.parent / "models/overnight_general_candidate"
        model_dir.mkdir(parents=True, exist_ok=True)
        cfg = json.loads(Path(pick["config"]).read_text())
        parent = Path(cfg["init_model"])
        if parent.is_absolute():
            if parent.is_relative_to(root / "snapshots"):
                possible = Path(*parent.relative_to(root / "snapshots").parts[1:])
                if (EXP.parent / possible).is_file() and digest(
                    EXP.parent / possible
                ) == provenance["parent_sha256"]:
                    parent = possible
            if parent.is_absolute() and parent.is_relative_to(root):
                parent = Path("experiments/results") / root.name / parent.relative_to(root)
        cfg.update(
            training_sky_profile=cfg.get("sky_profile", "reference"),
            sky_profile="reference",
            speed_guidance="route",
            out="experiments/results/night_20261212",
            bc_demos=None,
            init_model=str(parent),
            training_parent_sha256=provenance["parent_sha256"],
            selected_candidate=pick["name"],
            qualification=qualification["tag"],
        )
        shutil.copyfile(pick["model"], model_dir / "model.zip")
        save(model_dir / "config.json", cfg)
        if digest(model_dir / "model.zip") != pick["sha256"]:
            raise ValueError("packaging checksum mismatch")
        outcomes = [report[p]["scores"][pick["name"]] for p in ("core", "general")]
        lines = [
            "# Overnight general candidate",
            "",
            f"Frozen checkpoint `{pick['name']}`. **{qualification['tag'].capitalize()}.**",
            "",
            f"It finished {outcomes[0]['finished']}/{outcomes[0]['n']} core tasks and {outcomes[1]['finished']}/{outcomes[1]['n']} shifted tasks. The packaged configuration uses whole-route final-glide guidance.",
            "",
            "Run three demonstration flights from the repository root.",
            "",
            "```bash",
            "uv run python experiments/eval_model.py --model models/overnight_general_candidate/model.zip \\",
            "  --config models/overnight_general_candidate/config.json --level test:boss \\",
            "  --eval-episodes 3 --eval-seed-base 91000000 --out experiments/results/general-candidate-demo",
            "```",
            "",
            f"Archive SHA-256 `{pick['sha256']}`. The configuration records the parent checksum and the training and deployment sky settings.",
            "",
            "[Final comparisons](../../docs/overnight-data/decision.md) · [Clearance exposure](../../docs/overnight-data/clearance.md) · [Training recipe and ancestry](../../docs/overnight-data/reproduce-selected.md)",
        ]
        (model_dir / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(qualification))


if __name__ == "__main__":
    main()
