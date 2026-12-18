"""Prespecified selection, source and weight lock, and independent paired comparisons."""

import argparse
import json

import numpy as np
import world_routes as R
import world_routes_report as previous
import world_sense_report as metrics
import world_thermal as T
import world_thermal_report as tables
import world_trust as study
import world_visual as V
from world_transfer import digest
from world_trust_weather import DOCS, FILE

from soaring_rl.world import fleet

LOCK = DOCS / "freeze.json"
PRIOR = DOCS.parent / "routes"
BASES = ("core", "predict")


def save(name, obj):
    (DOCS / name).write_bytes((json.dumps(obj, allow_nan=False, indent=1) + "\n").encode())


def read(split, nominee=None):
    parent = json.loads((PRIOR / "val.json").read_text())
    rows, raw, archived, counts = {}, {}, {}, {}
    for arm in study.ALL:
        panels = R.CONFIRM if split == "trust" and arm in (*BASES, nominee) else R.MAIN
        for panel in panels:
            if arm == "core" and panel in R.WEATHER:
                rows[panel, arm] = rows[R.WEATHER[panel], arm]
                continue
            reused = split == "val" and arm in BASES
            folder = study.OUT
            if reused:
                folder = V.OUT if panel in T.MAIN else R.OUT
            entry = []
            for seed in R.SEEDS:
                path = folder / split / f"{panel}--{arm}-{seed}.csv"
                result = metrics.read(path, study.FIRST[split], archived if reused else raw)
                if (
                    result is None
                    or not result.frame.outcome.between(1, 4).all()
                    or not np.isfinite(result.values).all()
                ):
                    raise ValueError(path)
                entry.append(result)
                if arm in study.ARMS:
                    counts[path.stem] = json.loads(path.with_suffix(".json").read_text())
            rows[panel, arm] = entry
    old = {**parent["receipts"], **parent["archived"]}
    if any(old.get(k) != v for k, v in archived.items()):
        raise ValueError("Control differs from published validation")
    expected = {f"{split}/{p}--{a}-{s}.csv" for a, p, s in study.jobs(split, nominee)}
    if set(raw) != expected or len(archived) != (30 if split == "val" else 0):
        raise ValueError("Incomplete comparison")
    return rows, dict(receipts=raw, archived=archived, counts=counts)


def select(changes):
    def key(a):
        c = changes[a + "-predict"]
        ok = not any(previous.limits(changes[a + "-" + b]) for b in BASES)
        return ok, c["score"][0], c["degraded"]["score"][0]

    return max(study.ARMS, key=key)


def decision(val, final, nominee):
    if nominee != select(val):
        raise ValueError("Cannot substitute an arm")

    # Apply exactly the previous study's gates to the sole validation nominee.
    def keyed(data):
        return {"rank-" + b: data[nominee + "-" + b] for b in BASES}

    return previous.decision(keyed(val), keyed(final))


def manifest():
    root = fleet.ROOT
    parent = json.loads((PRIOR / "freeze.json").read_text())
    for key, sha in parent["code"].items():
        if previous.normalized(root / key) != sha:
            raise ValueError("Parent code changed " + key)
    code = [DOCS / "design.md"] + [
        p
        for p in sorted((root / "experiments").glob("world_trust*.py"))
        if not p.stem.endswith("_media")
    ]
    files = [
        DOCS / "training.json",
        DOCS / "val.json",
        DOCS / "weather.json",
        FILE,
        PRIOR / "val.json",
        PRIOR / "freeze.json",
        T.CORE / "core-finder.pt",
        T.CORE / "lift.pt",
    ]
    for seed in R.SEEDS:
        files.extend([T.parent(seed), R.predictor(seed), study.OUT / f"trust-{seed}.pt"])
    hashes = {p.relative_to(root).as_posix(): digest(p) for p in files}
    for k, v in hashes.items():
        if parent["files"].get(k, v) != v:
            raise ValueError("Parent input changed " + k)
    val = json.loads((DOCS / "val.json").read_text())
    nominee = select(val["changes"])
    if nominee != val["nominee"]:
        raise ValueError("Invalid selection")
    return dict(
        first=study.FIRST["trust"],
        seeds=list(R.SEEDS),
        nominee=nominee,
        code={
            **parent["code"],
            **{p.relative_to(root).as_posix(): previous.normalized(p) for p in code},
        },
        files=hashes,
    )


def freeze():
    data = manifest()
    with LOCK.open("x", encoding="utf8", newline="\n") as fp:
        json.dump(data, fp, indent=1)
        fp.write("\n")
    print("Locked", data["nominee"])


def verify():
    lock = json.loads(LOCK.read_text())
    if lock != manifest():
        raise ValueError("Evidence changed after lock")
    return lock["nominee"]


def report(split):
    if split == "val":
        if LOCK.exists():
            raise FileExistsError(LOCK)
        save(
            "training.json",
            {s: json.loads((study.OUT / f"trust-{s}.json").read_text()) for s in R.SEEDS},
        )
        nominee = None
        book = fleet.Book.load()
    else:
        nominee = verify()
        book = fleet.Book(FILE)
    rows, data = read(split, nominee)
    tables.aggregate(rows).to_csv(DOCS / f"{split}-scores.csv", index=False, float_format="%.8f")
    tables.conditions(rows, book).to_csv(
        DOCS / f"{split}-conditions.csv", index=False, float_format="%.8f"
    )
    changes = {}
    for arm in ("predict", *study.ARMS):
        for base in BASES:
            if arm == base:
                continue
            panels = R.CONFIRM if split == "trust" and arm in ("predict", nominee) else R.MAIN
            c = previous.compare(rows, arm, base, panels)
            changes[arm + "-" + base] = c
            print(arm, base, np.round(c["score"], 3), c["failures"])
    data.update(changes=changes, nominee=nominee or select(changes))
    if split == "trust":
        val = json.loads((DOCS / "val.json").read_text())
        bad = decision(val["changes"], changes, nominee)
        data.update(promote=not bad, failures=bad)
        print("Promotion", nominee, not bad, bad)
    save(split + ".json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    stages = dict(
        validation=lambda: report("val"),
        freeze=freeze,
        verify=verify,
        confirmation=lambda: report("trust"),
    )
    p.add_argument("stage", choices=stages)
    stages[p.parse_args().stage]()
