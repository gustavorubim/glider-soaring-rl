"""Verify a locked campaign against complete paired test panels and package its evidence."""

import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path
from statistics import mean

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import digest, gate, measure, paired, read_rows, save  # noqa: E402
from overnight.panels import cases  # noqa: E402


def table(root, panel, cand):
    rows = []
    for meta in sorted((root / "bench").glob(f"{panel}-*/{cand['name']}.json")):
        m = json.loads(meta.read_text())
        identity = m["identity"]
        if identity["panel"] != panel or identity.get("neutral") or not identity.get("condition"):
            continue
        actual = meta.with_suffix(".csv")
        if (
            identity["model"] != cand["sha256"]
            or identity["config"] != cand["config_sha256"]
            or digest(actual) != m["result_sha256"]
        ):
            raise ValueError(f"input or result identity mismatch at {meta}")
        logfile = root / "logs" / (meta.parent.name + "-" + cand["name"] + ".log")
        receipt = json.loads(logfile.read_text().splitlines()[-1])
        if receipt["model"] != cand["sha256"] or receipt["episodes"] != m["episodes"]:
            raise ValueError(f"missing matching execution receipt for {actual}")
        rows.extend(read_rows(actual))
    expected = {(n, str(seed)) for n, _, _, seed in cases(panel)}
    if len(rows) != len(expected) or {(r["condition"], r["seed"]) for r in rows} != expected:
        raise ValueError(f"incomplete or repeated sealed tasks in {panel}, {cand['name']}")
    return sorted(rows, key=lambda r: (r["condition"], int(r["seed"])))


def compare(reference, rows):
    from overnight.efficiency import shared_efficiency

    stats = paired(reference, rows)
    stats["shared_flight_efficiency"] = shared_efficiency(reference, rows)
    left = {(r["condition"], r["seed"]): r for r in reference}
    strata = {}
    for b in rows:
        a = left[b["condition"], b["seed"]]
        strata.setdefault(b["condition"], []).append(
            int(b["outcome"] == "finished") - int(a["outcome"] == "finished")
        )
    rng = np.random.default_rng(7122026)
    samples = np.zeros(6000)
    for values in strata.values():
        samples += rng.choice(values, size=(len(samples), len(values)), replace=True).sum(axis=1)
    stats["delta_percentage_points"] = 100 * (stats["wins"] - stats["losses"]) / len(rows)
    stats["paired_bootstrap_ci95_pp"] = np.percentile(
        samples * 100 / len(rows), [2.5, 97.5]
    ).tolist()
    n = stats["wins"] + stats["losses"]
    stats["paired_sign_p"] = (
        min(
            1.0,
            2 * sum(math.comb(n, k) for k in range(min(stats["wins"], stats["losses"]) + 1)) / 2**n,
        )
        if n
        else 1.0
    )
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
            draw = sampler(np.random.default_rng(int(x["seed"])))
            geom = geometry(build_task(draw["turnpoints"]))
            if abs(geom["km"] - float(x["km"])) > 1e-8:
                raise ValueError("independent course-length reconstruction differs")
            geometries.append(dict(panel=panel, condition=key[0], seed=key[1], **geom))
            if geom["overlapping_pairs"] == 0:
                clean_ids.add(key)
        report[panel] = dict(
            scores={name: measure(rows) for name, rows in data.items()},
            paired={ref["name"]: compare(data[ref["name"]], rr) for ref in refs},
        )
        report[panel]["geometry_sensitivity"] = {
            name: measure([x for x in rows if (x["condition"], x["seed"]) in clean_ids])
            for name, rows in data.items()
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
    challenge_files = sorted((root / "challenges").glob("*.json"))
    if not challenge_files:
        raise ValueError("missing fresh post-lock challenge blocks")
    extra = {}
    for c in all_c:
        samples = [json.loads(f.read_text())["scores"][c["name"]] for f in challenge_files]
        extra[c["name"]] = dict(
            blocks=len(samples),
            episodes=sum(x["n"] for x in samples),
            finished=sum(x["finished"] for x in samples),
            safe=sum(x["safe"] for x in samples),
            landouts=sum(x["landouts"] for x in samples),
            mean_cost=mean(x["cost"] for x in samples),
        )
    save(
        out / "qualification.json",
        dict(
            decision=qualification,
            provenance=provenance,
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
        cfg.update(
            training_sky_profile=cfg.get("sky_profile", "reference"),
            sky_profile="reference",
            speed_guidance="route",
            out="experiments/results/night_20261212",
            bc_demos=None,
            init_model=Path(cfg["init_model"]).name,
            selected_candidate=pick["name"],
            qualification=qualification["tag"],
        )
        shutil.copyfile(pick["model"], model_dir / "model.zip")
        save(model_dir / "config.json", cfg)
        if digest(model_dir / "model.zip") != pick["sha256"]:
            raise ValueError("packaging checksum mismatch")
    print(json.dumps(qualification))


if __name__ == "__main__":
    main()
