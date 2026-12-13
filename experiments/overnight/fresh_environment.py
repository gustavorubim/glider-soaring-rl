"""Compare a freshly installed Python environment to the pinned scoring receipts on matched development starts."""

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import digest, read_rows, save  # noqa: E402
from overnight.panels import cases  # noqa: E402

NAMES = [
    "cap",
    "control.s711.k375000",
    "windtrial_sonde_log_mix.s7601.k125000",
    "divert_ppo.s2602.k250000",
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--python", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--profile", choices=("fresh", "versioned"), default="fresh")
    a = p.parse_args()
    root = a.root.resolve()
    engine = a.engine.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    label = a.profile + "-environment"
    working = (
        root
        / "package-verification"
        / ("runtime-panel" if a.profile == "fresh" else "versioned-panel")
    )
    working.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["NUMBA_CACHE_DIR"] = str(working / "numba")
    env["MPLCONFIGDIR"] = str(working / "mpl")
    reg = json.loads((root / "state.json").read_text())["registry"]
    expected = {(label, str(seed)) for label, _, _, seed in cases("rank") if seed % 1000 < 2}
    # Keep the venv interpreter symlink; resolving it would switch back to its base installation.
    python = str(a.python.absolute())

    def run(n):
        c = reg[n]
        file = working / (n + ".csv")
        ref = root / "bench/rank" / (n + ".csv")
        meta = json.loads(ref.with_suffix(".json").read_text())
        if (
            meta["identity"]["engine"] != str(engine)
            or meta["result_sha256"] != digest(ref)
            or meta["identity"]["model"] != digest(c["model"])
            or meta["identity"]["config"] != digest(c["config"])
        ):
            raise ValueError("unverified canonical receipt")
        with (working / (n + ".log")).open("w") as f:
            subprocess.run(
                [
                    python,
                    str(engine / "experiments/overnight/bench.py"),
                    "--model",
                    c["model"],
                    "--config",
                    c["config"],
                    "--panel",
                    "rank",
                    "--count",
                    "2",
                    "--mode",
                    "route",
                    "--out",
                    str(file),
                ],
                cwd=engine,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
        base = {(row["condition"], row["seed"]): row for row in read_rows(ref)}
        other = read_rows(file)
        if {(x["condition"], x["seed"]) for x in other} != expected or len(other) != len(expected):
            raise ValueError("incomplete version comparison")
        pairs = []
        for b in other:
            old = base[b["condition"], b["seed"]]
            pairs.append(
                dict(
                    policy=n,
                    condition=b["condition"],
                    seed=b["seed"],
                    start_matches=old["fingerprint"] == b["fingerprint"],
                    original_outcome=old["outcome"],
                    fresh_outcome=b["outcome"],
                    original_seconds=float(old["seconds"]),
                    fresh_seconds=float(b["seconds"]),
                    original_low_s=float(old["low_s"]),
                    fresh_low_s=float(b["low_s"]),
                    original_min_alt=float(old["min_alt"]),
                    fresh_min_alt=float(b["min_alt"]),
                    same_end=old["outcome"] == b["outcome"]
                    and all(
                        abs(float(old[k]) - float(b[k])) < 1e-6
                        for k in ("seconds", "low_s", "min_alt", "points", "circle_s", "straight_s")
                    ),
                )
            )
        return pairs

    with ThreadPoolExecutor(a.jobs) as pool:
        rows = [x for group in pool.map(run, NAMES) for x in group]
    with (out / (label + "-replays.csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    query = "import json,platform,importlib.metadata as m;print(json.dumps(dict(python=platform.python_version(),machine=platform.machine(),packages={k:m.version(k) for k in ('torch','numpy','numba','gymnasium','stable-baselines3','sb3-contrib','scipy','matplotlib')})))"
    runtimes = dict(
        canonical=json.loads(subprocess.check_output([sys.executable, "-c", query], text=True)),
        fresh=json.loads(subprocess.check_output([python, "-c", query], env=env, text=True)),
    )
    stats = {}
    for n in NAMES:
        pairs = [x for x in rows if x["policy"] == n]
        stats[n] = dict(
            n=len(pairs),
            matched_starts=sum(v["start_matches"] for v in pairs),
            matched_endpoints=sum(v["same_end"] for v in pairs),
            same_outcome=sum(v["original_outcome"] == v["fresh_outcome"] for v in pairs),
            canonical_finished=sum(v["original_outcome"] == "finished" for v in pairs),
            fresh_finished=sum(v["fresh_outcome"] == "finished" for v in pairs),
        )
    save(
        out / (label + ".json"),
        dict(
            engine=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=engine, text=True
            ).strip(),
            runtimes=runtimes,
            scores=stats,
        ),
    )
    save(root / (label + ".ready.json"), stats)


if __name__ == "__main__":
    main()
