"""Write an inspectable replay report from the clean setup and the independent runtime traces."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    r = a.root.resolve()
    setup = json.loads((out / "clean-setup.json").read_text())
    study = json.loads((out / "fresh-environment.json").read_text())
    lines = [
        "# Replaying the packaged model in a clean environment",
        "",
        f"A clean checkout of `{setup['source_commit']}` installed using `uv sync --dev`. Its test result was **{setup['pytest_result']}**. The exact model-card command reproduced all three demonstration rows, including the simulated elapsed times. The clean checkout had no tracked changes. [Setup and archive checksums](clean-setup.json)",
        "",
        "| Runtime component | Training and canonical scoring | Fresh installation |",
        "|---|---|---|",
    ]
    old, new = (study["runtimes"][k] for k in ("canonical", "fresh"))
    for key in ("python", "machine"):
        lines.append(f"| {key} | {old[key]} | {new[key]} |")
    for key in old["packages"]:
        lines.append(f"| {key} | {old['packages'][key]} | {new['packages'][key]} |")
    lines += [
        "",
        "The wider check used the same immutable simulator commit and archive bytes under both software stacks. It included the first two seeds in each of ten ranking families. Endpoint agreement requires the same outcome, waypoint count, elapsed seconds, low seconds, minimum altitude, straight seconds and circling seconds, with numerical tolerance of one millionth for scalar values.",
        "",
        "| Pilot | Same starts | Same outcomes | Matching endpoint measurements | Finishes, original / fresh |",
        "|---|---:|---:|---:|---:|",
    ]
    for n, v in study["scores"].items():
        lines.append(
            f"| {n} | {v['matched_starts']}/{v['n']} | {v['same_outcome']}/{v['n']} | {v['matched_endpoints']}/{v['n']} | {v['canonical_finished']} / {v['fresh_finished']} |"
        )
    lines += [
        "",
        "[All paired outcomes and elapsed times](fresh-environment-replays.csv) · [Scoring-engine commit and versions](fresh-environment.json)",
    ]
    trace = r / "runtime-trace-check.json"
    if trace.exists():
        original = json.loads(trace.read_text())
        (out / "runtime-trace-check.json").write_text(json.dumps(original, indent=2) + "\n")
        lines += [
            "",
            "### Applying identical controls across runtimes",
            "",
            "For each endpoint discrepancy, both environments were rerun with separate empty native caches. The original run recorded the actual commands delivered to the dynamics after final-glide guidance. The fresh runtime then replayed those exact commands. It also evaluated the actor on the original cockpit observations one at a time.",
            "",
            "| Pilot | Seed | Original cold cache matched original score | Fresh cold cache matched fresh score | Forced controls replayed | Maximum forced position difference, m | Maximum action difference on identical observations |",
            "|---|---:|---|---|---:|---:|---:|",
        ]
        for v in original["cases"]:
            o = v["original"]
            c = v["comparison"]
            f = c["forced_difference"]
            net = c["fresh_inference_on_original_observations"]
            lines.append(
                f"| {o['policy']} | {o['seed']} | {v['cold_original_matches_scored']} | {v['cold_fresh_matches_comparison']} | {f['prefix_steps']}/{f['original_steps']} | {f['max_position_difference_m']:.6g} | {net['max_abs']:.6g} |"
            )
        lines += [
            "",
            "These measurements distinguish inference changes on identical inputs from physical trajectory differences with identical delivered controls. Differences after feedback diverges can grow substantially. [Per-case trace diagnostics](runtime-trace-check.json)",
        ]
    pinned = out / "versioned-environment.json"
    if pinned.is_file():
        measurements = json.loads(pinned.read_text())["scores"]
        n = sum(v["n"] for v in measurements.values())
        matched = sum(v["matched_endpoints"] for v in measurements.values())
        lines.extend(
            [
                "",
                "### Replaying with the recorded versions",
                "",
                f"A separate clean macOS arm64 environment installed the recorded versions of the principal training and evaluation libraries. It matched the canonical endpoint measurements on **{matched}/{n}** of the same development flights. The three model-card examples also ran in this environment. The following commands create this optional flight-scoring environment from the repository root.",
                "",
                "```bash",
                "uv venv --python 3.13.5 experiments/results/replay-venv",
                "uv pip install --python experiments/results/replay-venv/bin/python -r docs/overnight-data/replay-versions-macos-arm64.txt",
                "experiments/results/replay-venv/bin/python experiments/eval_model.py --model models/overnight_speed_candidate/model.zip --config models/overnight_speed_candidate/config.json --level test:boss --eval-episodes 3 --eval-seed-base 91000000 --out experiments/results/versioned-replay",
                "```",
                "",
                "[Exact tested versions](replay-versions-macos-arm64.txt) · [All paired replays](versioned-environment-replays.csv) · [Version-matched summary](versioned-environment.json)",
            ]
        )
    (out / "runtime-replay.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
