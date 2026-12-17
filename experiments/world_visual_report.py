"""Select on validation, lock source and weights, then score one independent comparison."""

import argparse
import hashlib
import json

import numpy as np
import world_sense_report as R
import world_thermal as T
import world_thermal_report as G
from world_thermal_probe import instrument
from world_transfer import digest
from world_visual import ARMS, FIRST, OUT, SEEDS
from world_visual_weather import DOCS, FILE

from soaring_rl.world import fleet

LOCK = DOCS / "freeze.json"
CHALLENGERS = ("predict", "direct")


def save(name, obj):
    (DOCS / name).write_bytes((json.dumps(obj, indent=1, allow_nan=False) + "\n").encode())


def read(split, arms, panels, raw):
    rows = {}
    for arm in arms:
        for panel in panels:
            group = []
            for s in SEEDS:
                path = OUT / split / f"{panel}--{arm}-{s}.csv"
                item = R.read(path, FIRST[split], raw)
                if (
                    item is None
                    or not item.frame.outcome.between(1, 4).all()
                    or not np.isfinite(item.values).all()
                ):
                    raise ValueError(path)
                group.append(item)
            rows[panel, arm] = group
    return rows


def physics(rows):
    archive = json.loads((T.DOCS / "val.json").read_text())["receipts"]
    receipts = {}
    before = G.read("val", ("core", "camera"), T.MAIN, receipts)
    if any(archive.get(k) != v for k, v in receipts.items()):
        raise ValueError("Archived comparison changed")
    pairs = dict(rows)
    pairs.update({(p, "previous-" + a): v for (p, a), v in before.items()})
    changes = {a: G.compare(pairs, a, "previous-" + a, T.MAIN) for a in ("core", "camera")}
    probe = {
        lag: {
            deg: round(instrument(deg, lag, 1) - instrument(deg, lag, 0), 6)
            for deg in range(0, 360, 45)
        }
        for lag in (1, 2, 3)
    }
    save("physics.json", dict(probe=probe, changes=changes, receipts=receipts))
    return pairs


def contrasts(rows, arm, panels):
    out = {"core": G.compare(rows, arm, "core", panels)}
    out["camera"] = G.compare(rows, arm, "camera", T.MAIN)
    if arm == "direct":
        out["control"] = G.compare(rows, arm, "control", T.MAIN)
    return out


def eligible(comparisons):
    return not any(c["failures"] for c in comparisons.values())


def winner(changes):
    return max(CHALLENGERS, key=lambda arm: (eligible(changes[arm]), changes[arm]["core"]["rank"]))


def decision(validation, final):
    """Guard every comparison, then require the same metric against all baselines."""
    bad = [
        f"{phase} vs {name} {fail}"
        for phase, comparisons in (("validation", validation), ("confirmation", final))
        for name, c in comparisons.items()
        for fail in c["failures"]
    ]
    for panel in T.EXTRA:
        if final["core"]["panels"][panel]["finish"][0] < -1:
            bad.append(panel + " completion")

    def completion(c):
        return c["score"][1] > 0 and sum(x > 0 for x in c["by_seed"]) >= 4

    def speed(c):
        n = c["panels"]["normal"]
        return (
            n["speed"][0] >= 1 and n["speed"][1] > 0 and sum(x > 0 for x in n["speed_by_seed"]) >= 4
        )

    if not any(all(test(c) for c in final.values()) for test in (completion, speed)):
        bad.append("No common performance criterion passed")
    return bad


def tables(split, rows, book):
    G.aggregate(rows).to_csv(DOCS / f"{split}-scores.csv", index=False, float_format="%.7f")
    G.conditions(rows, book).to_csv(
        DOCS / f"{split}-conditions.csv", index=False, float_format="%.7f"
    )


def validation():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    raw = {}
    rows = read("val", ARMS, T.MAIN, raw)
    changes = {arm: contrasts(rows, arm, T.MAIN) for arm in CHALLENGERS}
    finalist = winner(changes)
    controls = {k: G.compare(rows, k, "core", T.MAIN) for k in ("camera", "control")}
    tables("val", physics(rows), fleet.Book.load())
    save("prediction.json", {s: json.loads((OUT / f"predict-{s}.json").read_text()) for s in SEEDS})
    save("val.json", dict(finalist=finalist, changes=changes, controls=controls, receipts=raw))
    print(finalist, changes[finalist]["core"]["score"], eligible(changes[finalist]))


def manifest(arm):
    root = fleet.ROOT
    sources = [*sorted((root / "soaring_rl/world").glob("*.py")), DOCS / "design.md"]
    for key in (
        "visual*",
        "thermal*",
        "sense",
        "sense_centre",
        "sense_study",
        "sense_report",
        "sense_weather",
        "les",
        "train",
        "transfer",
    ):
        sources.extend(sorted((root / "experiments").glob(f"world_{key}.py")))
    files = [FILE, T.CORE / "core-finder.pt", T.CORE / "lift.pt", *[T.parent(s) for s in SEEDS]]
    files.extend(OUT / f"{a}-{s}.pt" for a in ("direct", "predict", "control") for s in SEEDS)
    files.extend(DOCS / n for n in ("val.json", "physics.json", "weather.json", "prediction.json"))
    code = {
        p.relative_to(root).as_posix(): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for p in sources
        if not p.stem.endswith("_media")
    }
    return dict(
        finalist=arm,
        first=FIRST["visual"],
        seeds=list(SEEDS),
        code=code,
        files={p.relative_to(root).as_posix(): digest(p) for p in files},
    )


def freeze():
    val = json.loads((DOCS / "val.json").read_text())
    if winner(val["changes"]) != val["finalist"]:
        raise ValueError("Selection changed")
    with LOCK.open("x") as out:
        json.dump(manifest(val["finalist"]), out, indent=1)


def verify():
    lock = json.loads(LOCK.read_text())
    arm = lock["finalist"]
    if manifest(arm) != lock:
        raise ValueError("Study changed after freeze")
    return arm


def confirmation():
    arm = verify()
    raw = {}
    all_panels = (*T.MAIN, *T.EXTRA)
    rows = read("visual", ("core", arm), all_panels, raw)
    rows.update(
        read("visual", ("camera", "control") if arm == "direct" else ("camera",), T.MAIN, raw)
    )
    final = contrasts(rows, arm, all_panels)
    val = json.loads((DOCS / "val.json").read_text())["changes"][arm]
    failures = decision(val, final)
    tables("visual", rows, fleet.Book(FILE))
    save(
        "visual.json",
        dict(
            finalist=arm,
            changes=final,
            promote=not failures,
            failures=failures,
            receipts=raw,
            camera=G.compare(rows, "camera", "core", T.MAIN),
        ),
    )
    print(arm, final["core"]["score"], failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stages = dict(validation=validation, freeze=freeze, verify=verify, confirmation=confirmation)
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()
