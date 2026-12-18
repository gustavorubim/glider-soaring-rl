"""Audit tasks, lock the candidate and report paired results against both incumbent pilots."""

import argparse
import hashlib
import json

import numpy as np
import world_routes as study
import world_sense_report as R
import world_thermal as T
import world_thermal_report as G
import world_visual as V
from world_routes_weather import DOCS, FILE
from world_transfer import digest

from soaring_rl.world import fleet

LOCK = DOCS / "freeze.json"
PREVIOUS = T.DOCS.parent / "visual"
BASELINES = ("core", "predict")


def save(name, obj):
    (DOCS / name).write_bytes((json.dumps(obj, allow_nan=False, indent=1) + "\n").encode())


def normalized(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(split):
    panels = study.VALIDATION if split == "val" else study.CONFIRM
    rows, raw, reused = {}, {}, {}
    prior = json.loads((PREVIOUS / "val.json").read_text())["receipts"]
    for panel in panels:
        for arm in (*BASELINES, "rank"):
            # Every comparison shares the same Core outcomes at the corresponding gust level.
            key = study.WEATHER.get(panel, panel) if arm == "core" else panel
            if key != panel:
                rows[panel, arm] = rows[key, arm]
                continue
            old = split == "val" and key in T.MAIN and arm in BASELINES
            folder = (V.OUT if old else study.OUT) / split
            flights = []
            for seed in study.SEEDS:
                path = folder / f"{key}--{arm}-{seed}.csv"
                item = R.read(path, study.FIRST[split], reused if old else raw)
                if (
                    item is None
                    or not item.frame.outcome.between(1, 4).all()
                    or not np.isfinite(item.values).all()
                ):
                    raise ValueError(path)
                flights.append(item)
            rows[panel, arm] = flights
    if any(prior.get(k) != v for k, v in reused.items()):
        raise ValueError("Reused controls differ from published scores")
    expected = {f"{split}/{k}--{a}-{s}.csv" for a, k, s in study.jobs(split)}
    if set(raw) != expected:
        raise ValueError("Incomplete evidence")
    return rows, raw, reused


def limits(changes):
    p = changes["panels"]["normal"]
    metrics = dict(
        primary=changes["score"][0],
        completion=p["finish"][0],
        reserve=p["reserve"][0],
        speed=p["speed"][0],
    )
    bad = [name for name, x in metrics.items() if x < -0.5]
    for panel in study.MAIN:
        if changes["panels"][panel]["no_field"][0] > 0.25:
            bad.append(panel + " misses")
    return bad


def compare(rows, arm, base, panels):
    result = G.compare(rows, arm, base, panels)

    def group(name, settings):
        return [[rows[p, name][i] for p in settings] for i in range(len(study.SEEDS))]

    for label, subset in (
        ("standard", study.MAIN[:2]),
        ("degraded", study.MAIN[2:]),
        ("primary", study.MAIN),
    ):
        score, seeds = R.score_change(group(arm, subset), group(base, subset))
        result[label] = dict(score=score, by_seed=seeds)
    result.update(result["primary"])
    result.pop("rank", None)
    result["failures"] = limits(result)
    return result


def camera_effects(rows):
    """Descriptive paired comparisons with each pilot's own standard view at the same gust level."""
    effects = {}
    for arm in ("predict", "rank"):
        group = {}
        for panel, reference in study.WEATHER.items():
            if (panel, arm) in rows:
                pairs = list(zip(rows[panel, arm], rows[reference, arm], strict=True))
                group[panel] = R.change(pairs)
        # Pool the two gust settings on each task before resampling.
        mixed = [[rows[p, arm][i] for p in study.MAIN[2:]] for i in range(len(study.SEEDS))]
        standard = [[rows[p, arm][i] for p in study.MAIN[:2]] for i in range(len(study.SEEDS))]
        score, seeds = R.score_change(mixed, standard)
        effects[arm] = dict(panels=group, mixed_minus_standard=score, by_seed=seeds)
    return effects


def decision(val, final):
    reasons = []
    for base in BASELINES:
        key = "rank-" + base
        for label, scores in (("val", val), ("routes", final)):
            reasons.extend(f"{label} vs {base} {s}" for s in limits(scores[key]))
        c = final[key]
        if c["score"][1] <= 0:
            reasons.append("interval vs " + base)
        if sum(x > 0 for x in c["by_seed"]) < 4:
            reasons.append("seed count vs " + base)
        for panel in ("false", "stress"):
            if c["panels"][panel]["finish"][0] < -1:
                reasons.append(f"{panel} vs {base}")
    return reasons


def manifest():
    root = fleet.ROOT
    old = study.OLD
    for key, sha in old["code"].items():
        if normalized(root / key) != sha:
            raise ValueError("Parent sources changed: " + key)
    sources = [DOCS / "design.md"]
    sources += [
        p
        for p in sorted((root / "experiments").glob("world_routes*.py"))
        if not p.stem.endswith("_media")
    ]
    files = [
        FILE,
        DOCS / "val.json",
        DOCS / "weather.json",
        DOCS / "training.json",
        T.CORE / "core-finder.pt",
        T.CORE / "lift.pt",
        PREVIOUS / "val.json",
    ]
    for seed in study.SEEDS:
        files.extend([study.predictor(seed), T.parent(seed), study.OUT / f"rank-{seed}.pt"])
    for path in files:
        k = path.relative_to(root).as_posix()
        if k in old["files"] and digest(path) != old["files"][k]:
            raise ValueError("Parent input changed: " + k)
    return dict(
        first=study.FIRST["routes"],
        seeds=list(study.SEEDS),
        code={**old["code"], **{p.relative_to(root).as_posix(): normalized(p) for p in sources}},
        files={p.relative_to(root).as_posix(): digest(p) for p in files},
    )


def freeze():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    data = manifest()
    with LOCK.open("x", encoding="utf8", newline="\n") as file:
        json.dump(data, file, indent=1)
        file.write("\n")


def verify():
    if json.loads(LOCK.read_text()) != manifest():
        raise ValueError("Study changed after lock")


def report(split):
    if split == "val":
        if LOCK.exists():
            raise FileExistsError(LOCK)
        training = {s: json.loads((study.OUT / f"rank-{s}.json").read_text()) for s in study.SEEDS}
        save("training.json", training)
        panels = study.VALIDATION
        book = fleet.Book.load()
    else:
        verify()
        panels = study.CONFIRM
        book = fleet.Book(FILE)
    rows, receipts, reused = read(split)
    G.aggregate(rows).to_csv(DOCS / f"{split}-scores.csv", index=False, float_format="%.7f")
    G.conditions(rows, book).to_csv(
        DOCS / f"{split}-conditions.csv", index=False, float_format="%.7f"
    )
    comparisons = {}
    for a, b in (("predict", "core"), ("rank", "core"), ("rank", "predict")):
        c = compare(rows, a, b, panels)
        comparisons[a + "-" + b] = c
        print(a, b, c["score"], c["failures"])
    data = dict(changes=comparisons, camera=camera_effects(rows), receipts=receipts, archived=reused)
    if split == "routes":
        val = json.loads((DOCS / "val.json").read_text())
        bad = decision(val["changes"], comparisons)
        data.update(promote=not bad, failures=bad)
        print("decision", not bad, bad)
    save(split + ".json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stages = dict(
        validation=lambda: report("val"),
        freeze=freeze,
        verify=verify,
        confirmation=lambda: report("routes"),
    )
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()
