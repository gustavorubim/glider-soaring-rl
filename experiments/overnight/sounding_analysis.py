"""Verify July sounding twins and compare all fixed-budget policies on the same launch days."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import digest, measure, read_rows, save  # noqa: E402
from soaring_rl.envs.observed_wind import apply_sounding, catalogue  # noqa: E402
from soaring_rl.envs.wind_model import WindModel  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = a.root.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    original = json.loads((r / "observed-wind-development.json").read_text())
    names = list(original["sonde_dev"])
    expected = {day for day, _ in catalogue()[1]["development"]}
    data = {}
    scores = []
    for name in names:
        file = r / "bench/sonde_dev" / (name + ".csv")
        meta = json.loads(file.with_suffix(".json").read_text())
        if digest(file) != meta["result_sha256"]:
            raise ValueError("wind result changed")
        rows = read_rows(file)
        bins = {
            k: {v["sounding_day"]: v for v in rows if v["condition"].endswith("@" + k)}
            for k in ("sonde_dev", "sonde_log_dev")
        }
        if len(rows) != 2 * len(expected) or any(set(v) != expected for v in bins.values()):
            raise ValueError("missing or duplicated sounding day")
        gain = loss = 0
        for day in expected:
            measured, log_row = bins["sonde_dev"][day], bins["sonde_log_dev"][day]
            if (
                measured["seed"] != log_row["seed"]
                or measured["wind_twin_fingerprint"] != log_row["wind_twin_fingerprint"]
                or abs(float(measured["wind_1000_mps"]) - float(log_row["wind_1000_mps"])) > 1e-7
            ):
                raise ValueError("unmatched wind-profile control")
            gain += measured["outcome"] == "finished" and log_row["outcome"] != "finished"
            loss += log_row["outcome"] == "finished" and measured["outcome"] != "finished"
        data[name] = bins
        for key, subset in bins.items():
            scores.append(
                dict(
                    policy=name,
                    profile=key,
                    **measure(list(subset.values())),
                    measured_only_wins=gain,
                    log_only_wins=loss,
                )
            )
    days = []
    heights = np.arange(300.0, 1801.0, 100.0)
    for day in sorted(expected):
        ex = data["cap"]["sonde_dev"][day]
        seed = int(ex["seed"])
        winds = []
        for mode in ("sonde_dev", "sonde_log_dev"):
            w = WindModel()
            if apply_sounding(w, mode, seed, 0) != day:
                raise ValueError("date indexing changed")
            winds.append(np.asarray([w.get_wind_at_altitude(h) for h in heights]))
        rms = float(np.sqrt(np.mean(((winds[0] - winds[1]) ** 2).sum(axis=1))))
        finished = {
            k: sum(p[k][day]["outcome"] == "finished" for p in data.values())
            for k in ("sonde_dev", "sonde_log_dev")
        }
        days.append(
            dict(
                day=day,
                seed=seed,
                task=ex["condition"].split("@")[0],
                policies=len(data),
                wind_1000_mps=float(ex["wind_1000_mps"]),
                vector_rms_deviation_mps=rms,
                measured_finishes=finished["sonde_dev"],
                log_finishes=finished["sonde_log_dev"],
                difference=finished["sonde_dev"] - finished["sonde_log_dev"],
            )
        )
    for filename, rows in (("july-policies.csv", scores), ("july-sounding-days.csv", days)):
        with (out / filename).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    x = rankdata([v["vector_rms_deviation_mps"] for v in days])
    y = rankdata([v["difference"] for v in days])
    x = x - x.mean()
    y = y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    rho = float(x @ y / denom) if denom else None
    result = dict(
        days=len(days),
        policies=len(names),
        altitude_grid_m=heights.tolist(),
        paired_day_average_delta_finishes=float(np.mean([v["difference"] for v in days])),
        spearman_rho=rho,
        interpretation="descriptive association across July dates; policy variants and weather twins share each date",
    )
    save(out / "july-wind-analysis.json", result)
    lines = [
        "# July wind-profile comparison",
        "",
        "Each policy flew 29 courses twice, once with the measured altitude-dependent wind and once with a log profile matched at 1 km. Both runs used the same launch, thermal layout and cloud cues. Wind changes with altitude can affect both glide performance and thermal drift. The two profile versions share a date and course. Weather on successive dates may be correlated.",
        "",
        "| Training condition | Seed | Measured wind finishes | Log-profile finishes | Measured-only / log-only finishes |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "sonde_mix": "Measured-profile mix",
        "sonde_log_mix": "Log-profile mix matched at 1 km",
        "mixed": "Synthetic mixed weather",
    }
    for name in names:
        if name.startswith("windtrial_"):
            arm, seed = name.removeprefix("windtrial_").split(".s")
            label = labels[arm]
            seed = seed.split(".")[0]
        else:
            label = {
                "cap": "Capped reference",
                "warm": "Warm start",
                "weather_memory.s711.k125000": "Training parent",
            }[name]
            seed = "—"
        aa = next(v for v in scores if v["policy"] == name and v["profile"] == "sonde_dev")
        bb = next(v for v in scores if v["policy"] == name and v["profile"] == "sonde_log_dev")
        lines.append(
            f"| {label} | {seed} | {aa['finished']}/29 | {bb['finished']}/29 | {aa['measured_only_wins']} / {aa['log_only_wins']} |"
        )
    lines += [
        "",
        "All six trained policies are evaluated at the scheduled 500k-step checkpoint. The separately selected 125k ranking checkpoint is outside this fixed-budget comparison. The September–October transfer flights remain reserved for the locked policies.",
        "",
        "The two seeds in each training arm use the same 29 development dates. These paired counts describe transfer to that month. Testing on new dates requires the separate locked transfer panel.",
        "",
        "The per-day table also reports the RMS difference between the measured and matched log wind vectors from 300 to 1,800 m. The exploratory association with the change in the number of finishers across the nine policies uses a single row per date.",
        "",
        "[All policy outcomes](july-policies.csv) · [Matched launch days](july-sounding-days.csv) · [Day-level association](july-wind-analysis.json) · [Original wind data and filtering](../overnight-generalization.md#observed-florida-wind-profiles)",
    ]
    expanded = r / "matched-wind-validation.json"
    if expanded.is_file():
        matrix = json.loads(expanded.read_text())
        lines.extend(
            [
                "",
                "## Expanded checkpoint comparison",
                "",
                "This comparison was added after the first seed's 125k log-wind pilot led the synthetic ranking. It includes every planned arm and checkpoint. Each entry is the number of actual finishes.",
                "",
                "| Training seed | Steps | Weather used in training | Ranking / 80 | Measured July / 29 | Matched log July / 29 |",
                "|---:|---:|---|---:|---:|---:|",
            ]
        )
        for seed in (7601, 7602):
            for step in (125000, 500000):
                for arm in ("mixed", "sonde_log_mix", "sonde_mix"):
                    name = f"windtrial_{arm}.s{seed}.k{step}"
                    counts = [
                        matrix[k][name]["finished"] for k in ("rank", "sonde_dev", "sonde_log_dev")
                    ]
                    lines.append(
                        f"| {seed} | {step:,} | {labels[arm]} | {counts[0]} | {counts[1]} | {counts[2]} |"
                    )
        lines.extend(
            ["", "[Paired outcomes against each same-seed control](matched-wind-validation.json)"]
        )
    (out / "july-wind.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
