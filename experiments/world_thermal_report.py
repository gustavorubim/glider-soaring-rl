"""Validate the paired comparisons, select once and verify the independent test."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import world_sense_report as R
from world_thermal import CORE, DOCS, EXTRA, FILE, FIRST, MAIN, OUT, SEEDS, parent
from world_transfer import digest

from soaring_rl.world import fleet

CANDIDATES = ("geometry", "exit", "student", "camera", "short", "slow", "forecast")
REFERENCES = ("local", "lookahead")
LOCK = DOCS / "freeze.json"


def save(name, result):
    (DOCS / name).write_bytes((json.dumps(result, indent=1, allow_nan=False) + "\n").encode())


def read(split, arms, panels, raw):
    rows = {}
    for a in arms:
        for p in panels:
            items = []
            for s in SEEDS:
                path = OUT / split / f"{p}--{a}-{s}.csv"
                entry = R.read(path, FIRST[split], raw)
                if entry is None:
                    raise ValueError(f"Missing or incomplete {path}")
                if (
                    not entry.frame.outcome.between(1, 4).all()
                    or not np.isfinite(entry.values).all()
                ):
                    raise ValueError(f"Invalid records {path}")
                items.append(entry)
            rows[p, a] = items
    return rows


def compare(rows, arm, base, panels):
    out = {"panels": {}}
    for p in panels:
        pairs = list(zip(rows[p, arm], rows[p, base], strict=True))
        diff = R.change(pairs)
        singles = [R.delta(a, b) for a, b in pairs]
        diff["speed_by_seed"] = [float(np.nanmean(x[:, 5])) for x in singles]
        diff["common"] = sum(int(np.isfinite(x[:, 5]).sum()) for x in singles)
        diff["gains"] = sum(int((x[:, 0] > 0).sum()) for x in singles)
        diff["losses"] = sum(int((x[:, 0] < 0).sum()) for x in singles)
        out["panels"][p] = diff
    if set(MAIN) <= set(panels):

        def paired(k):
            return [[rows[p, k][i] for p in MAIN] for i in range(len(SEEDS))]

        out["score"], out["by_seed"] = R.score_change(paired(arm), paired(base))
        out["rank"] = out["score"][0] + 0.5 * out["panels"]["normal"]["speed"][0]
        out["failures"] = failures(out)
    return out


def failures(out):
    p = out["panels"]
    tests = {
        "completion": p["normal"]["finish"][0],
        "reserve": p["normal"]["reserve"][0],
        "speed": p["normal"]["speed"][0],
        "score": out["score"][0],
    }
    return [key for key, x in tests.items() if x < -0.5] + [
        f"{k} field misses" for k in MAIN if p[k]["no_field"][0] > 0.25
    ]


def winner(out):
    return max(CANDIDATES, key=lambda k: (not out[k]["failures"], out[k]["rank"]))


def gate(val, confirm, control=None):
    bad = list(val["failures"]) + list(confirm["failures"])
    for k in EXTRA:
        if confirm["panels"][k]["finish"][0] < -1:
            bad.append(k + " finishes")

    def test(c, metric):
        if metric == "score":
            return c["score"][1] > 0 and sum(x > 0 for x in c["by_seed"]) >= 4
        speed = c["panels"]["normal"]
        return (
            speed["speed"][0] >= 1
            and speed["speed"][1] > 0
            and sum(x > 0 for x in speed["speed_by_seed"]) >= 4
        )

    if not any(
        test(confirm, k) and (control is None or test(control, k)) for k in ("score", "speed")
    ):
        bad.append("neither performance criterion passed")
    return sorted(set(bad))


def aggregate(rows):
    table = []
    for (p, a), entry in rows.items():
        for s, v in zip(SEEDS, entry, strict=True):
            table.append(
                dict(
                    panel=p,
                    arm=a,
                    seed=s,
                    **R.level(v),
                    override=100 * (v.frame.overrides > 0).mean(),
                )
            )
    return pd.DataFrame(table)


def forecast_subset(frame, book):
    index = {
        (str(r), str(d)): i for i, (r, d) in enumerate(zip(book.region, book.day, strict=True))
    }
    ok = []
    for r, d, h in frame[["region", "day", "hour"]].itertuples(index=False, name=None):
        i = index[r, str(d)]
        hours = slice(h, h + 3)
        ok.append(
            h + 2 < 10
            and book.wind[i, hours].mean() < 9.5
            and book.top[i, hours].mean() >= 1000
            and book.wst[i, hours].mean() >= 1.75
            and book.usable(i, h + 2)
        )
    return np.array(ok)


def conditions(rows, book):
    base = rows["normal", "core"][0].frame
    picked = forecast_subset(base, book)
    table = []
    groups = {k: (base.condition == k).to_numpy() for k in sorted(base.condition.unique())}
    groups.update(preflight=picked, excluded=~picked)
    for (p, a), entry in rows.items():
        for name, m in groups.items():
            if not m.any():
                continue
            for x in entry:
                if not x.frame[["seed", "region", "day", "condition", "hour"]].equals(
                    base[["seed", "region", "day", "condition", "hour"]]
                ):
                    raise ValueError("Panel changed tasks")
            vals = np.stack([x.values[m, :5].mean(0) for x in entry]).mean(0)
            table.append(
                dict(
                    panel=p,
                    arm=a,
                    condition=name,
                    starts=int(m.sum()),
                    **dict(zip(R.LEVELS, vals, strict=True)),
                )
            )
    return pd.DataFrame(table)


def feasibility(rows):
    def outcomes(a):
        return np.stack([v.values[:, 0] > 0 for v in rows["normal", a]])

    c = outcomes("core")
    always = ~c.any(0)
    diag = dict(failed_all=int(always.sum()), mixed=int((c.any(0) & ~c.all(0)).sum()))
    for k in ("forecast", *REFERENCES):
        v = outcomes(k)
        diag[k] = dict(
            rescued_all_core_failures=int(v[:, always].any(0).sum()),
            gained=int((v & ~c).sum()),
            lost=int((c & ~v).sum()),
        )
    diag["unresolved"] = int(
        (always & ~np.stack([outcomes(k) for k in ("forecast", *REFERENCES)]).any((0, 1))).sum()
    )
    return diag


def write(split, rows, summary):
    book = fleet.Book(FILE) if split == "thermal" else fleet.Book.load()
    aggregate(rows).to_csv(DOCS / f"{split}-scores.csv", index=False, float_format="%.7f")
    conditions(rows, book).to_csv(
        DOCS / f"{split}-conditions.csv", index=False, float_format="%.7f"
    )
    save(split + ".json", summary)


def validation():
    receipts = {}
    rows = read("val", ("core", "extra", *CANDIDATES), MAIN, receipts)
    rows.update(read("val", REFERENCES, ("normal",), receipts))
    changes = {a: compare(rows, a, "core", MAIN) for a in (*CANDIDATES, "extra")}
    finalist = winner(changes)
    for arm in REFERENCES:
        changes[arm] = compare(rows, arm, "core", ("normal",))
    changes["student-extra"] = compare(rows, "student", "extra", MAIN)
    write(
        "val",
        rows,
        dict(finalist=finalist, changes=changes, receipts=receipts, feasibility=feasibility(rows)),
    )
    print("Selected", finalist, changes[finalist]["score"], changes[finalist]["failures"])


def artifact_paths(arm):
    paths = [
        CORE / "core-finder.pt",
        CORE / "lift.pt",
        FILE,
        DOCS / "val.json",
        DOCS / "weather.json",
    ]
    paths += [parent(s) for s in SEEDS]
    for k in {
        "geometry": ["geometry"],
        "exit": ["fork"],
        "student": ["student", "predict", "extra"],
    }.get(arm, []):
        paths += [OUT / f"{k}-{s}.pt" for s in SEEDS]
    return paths


def manifest(arm):
    root = fleet.ROOT
    sources = [*sorted((root / "soaring_rl/world").glob("*.py")), DOCS / "design.md"]
    for key in (
        "thermal*",
        "sense",
        "sense_centre",
        "sense_study",
        "sense_report",
        "les",
        "train",
        "transfer",
    ):
        sources += sorted((root / "experiments").glob(f"world_{key}.py"))
    code = {
        p.relative_to(root).as_posix(): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for p in sources
        if not p.stem.endswith("_media")
    }
    return dict(
        finalist=arm,
        first=FIRST["thermal"],
        seeds=list(SEEDS),
        code=code,
        files={p.relative_to(root).as_posix(): digest(p) for p in artifact_paths(arm)},
    )


def freeze():
    val = json.loads((DOCS / "val.json").read_text())
    arm = val["finalist"]
    raw = {}
    extra = read("val", ("core", arm), EXTRA, raw)
    with LOCK.open("x") as out:
        json.dump(
            {**manifest(arm), "sensitivity": compare(extra, arm, "core", EXTRA), "raw": raw},
            out,
            indent=1,
        )


def verify():
    locked = json.loads(LOCK.read_text())
    arm = locked["finalist"]
    for k, v in manifest(arm).items():
        if locked[k] != v:
            raise ValueError("Changed after selection: " + k)
    return arm


def confirmation():
    arm = verify()
    raw = {}
    panels = (*MAIN, *EXTRA)
    arms = ("core", arm, "extra") if arm == "student" else ("core", arm)
    rows = read("thermal", arms, panels, raw)
    against = compare(rows, arm, "core", panels)
    control = compare(rows, arm, "extra", panels) if arm == "student" else None
    val = json.loads((DOCS / "val.json").read_text())["changes"][arm]
    reasons = gate(val, against, control)
    write(
        "thermal",
        rows,
        dict(
            finalist=arm,
            against_core=against,
            against_extra=control,
            promote=not reasons,
            failures=reasons,
            receipts=raw,
        ),
    )
    print(arm, against["score"], reasons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validation", "freeze", "verify", "confirmation"])
    stage = parser.parse_args().stage
    {"validation": validation, "freeze": freeze, "verify": verify, "confirmation": confirmation}[
        stage
    ]()
