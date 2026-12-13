"""Render three reproducibly selected pairs from the release benchmark."""

import argparse
import csv
import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

from benchmark import ROOT, file_hash, write_csv
from profiles import profile


def select_cases(rows):
    keyed = {(r["panel"], r["agent"], r["condition"], r["seed"]): r for r in rows}

    def matches(panel, left, right):
        return [
            (r, keyed[panel, right, c, seed])
            for (p, a, c, seed), r in keyed.items()
            if p == panel and a == left
        ]

    core = matches("core", "unassisted", "completion")
    shared = [(a, b) for a, b in core if a["outcome"] == b["outcome"] == "finished"]
    ratios = [float(b["seconds"]) / float(a["seconds"]) for a, b in shared]
    typical = shared[min(range(len(shared)), key=lambda i: abs(ratios[i] - median(ratios)))]
    shifted = matches("general", "cruise", "completion")

    def first(winner):
        return min(
            (
                pair
                for pair in shifted
                if pair[winner]["outcome"] == "finished"
                and pair[1 - winner]["outcome"] != "finished"
            ),
            key=lambda pair: int(pair[0]["seed"]),
        )

    return [
        ("core-guidance", "Whole-route guidance on a typical shared finish", typical),
        ("shifted-completion", "Shifted sky · eight-frame pilot finishes", first(1)),
        ("shifted-cruise", "Shifted sky · clearance-trained pilot finishes", first(0)),
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, required=True, help="release benchmark output directory")
    p.add_argument("--out", type=Path, required=True, help="directory for GIFs and case index")
    a = p.parse_args()
    with gzip.open(a.scores / "flights.csv.gz", "rt", newline="") as f:
        selected = select_cases(list(csv.DictReader(f)))
    inputs = json.loads((a.scores / "manifest.json").read_text())["inputs"]
    a.out.mkdir(parents=True, exist_ok=True)
    registry, index = {}, []
    labels = {
        "completion": "Eight frames + guidance",
        "unassisted": "Eight frames alone",
        "cruise": "Clearance-trained + guidance",
    }
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for slug, title, pair in selected:
            agents = [r["agent"] for r in pair]
            modes = []
            for r in pair:
                n = r["agent"]
                model, config, mode = profile(n)
                if inputs["agents"][n] != dict(
                    model_sha256=file_hash(model), config_sha256=file_hash(config), guidance=mode
                ):
                    raise ValueError(f"packaged profile differs from benchmark: {n}")
                registry[n] = dict(model=str(model), config=str(config))
                modes.append(mode)
                write_csv(work / f"{n}.csv", [r])
            state = work / "registry.json"
            state.write_text(json.dumps(dict(registry=registry)))
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "experiments/overnight/film.py"),
                    "--engine",
                    str(ROOT),
                    "--scores",
                    str(work),
                    "--registry",
                    str(state),
                    "--policies",
                    *agents,
                    "--labels",
                    *(labels[n] for n in agents),
                    "--modes",
                    *modes,
                    "--condition",
                    pair[0]["condition"],
                    "--seed",
                    pair[0]["seed"],
                    "--title",
                    title,
                    "--out",
                    str(a.out / f"{slug}.gif"),
                ],
                check=True,
            )
            index.append(dict(gif=f"{slug}.gif", title=title, flights=pair))
    (a.out / "cases.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    main()
