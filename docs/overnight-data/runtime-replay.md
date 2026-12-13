# Replaying the packaged model in a clean environment

A clean checkout of `64e92ca1ca973afff2e52989496eebc841b3baa1` installed using `uv sync --dev`. Its test result was **119 passed in 26.34s**. The exact model-card command reproduced all three demonstration rows, including the simulated elapsed times. The clean checkout had no tracked changes. [Setup and archive checksums](clean-setup.json)

| Runtime component | Training and canonical scoring | Fresh installation |
|---|---|---|
| python | 3.13.5 | 3.13.5 |
| machine | arm64 | arm64 |
| torch | 2.9.1 | 2.15.0 |
| numpy | 2.1.3 | 2.5.5 |
| numba | 0.61.0 | 0.68.1 |
| gymnasium | 0.29.1 | 1.4.0 |
| stable-baselines3 | 2.7.1 | 2.9.2 |
| sb3-contrib | 2.7.1 | 2.8.0 |
| scipy | 1.15.3 | 1.18.1 |
| matplotlib | 3.10.0 | 3.11.2 |

The wider check used the same immutable simulator commit and archive bytes under both software stacks. It included the first two seeds in each of ten ranking families. Endpoint agreement requires the same outcome, waypoint count, elapsed seconds, low seconds, minimum altitude, straight seconds and circling seconds, with numerical tolerance of one millionth for scalar values.

| Pilot | Same starts | Same outcomes | Matching endpoint measurements | Finishes, original / fresh |
|---|---:|---:|---:|---:|
| cap | 20/20 | 20/20 | 19/20 | 11 / 11 |
| control.s711.k375000 | 20/20 | 20/20 | 19/20 | 11 / 11 |
| windtrial_sonde_log_mix.s7601.k125000 | 20/20 | 20/20 | 20/20 | 13 / 13 |
| divert_ppo.s2602.k250000 | 20/20 | 19/20 | 18/20 | 14 / 13 |

[All paired outcomes and elapsed times](fresh-environment-replays.csv) · [Scoring-engine commit and versions](fresh-environment.json)

### Applying identical controls across runtimes

For each endpoint discrepancy, both environments were rerun with separate empty native caches. The original run recorded the actual commands delivered to the dynamics after final-glide guidance. The fresh runtime then replayed those exact commands. It also evaluated the actor on the original cockpit observations one at a time.

| Pilot | Seed | Original cold cache matched original score | Fresh cold cache matched fresh score | Forced controls replayed | Maximum forced position difference, m | Maximum action difference on identical observations |
|---|---:|---|---|---:|---:|---:|
| cap | 3302001 | True | True | 8763/8763 | 1.79998e-10 | 0 |
| control.s711.k375000 | 3309000 | True | True | 12609/12609 | 7.33929e-10 | 0 |
| divert_ppo.s2602.k250000 | 3308000 | True | True | 12923/12923 | 1.08934e-09 | 0 |
| divert_ppo.s2602.k250000 | 3308001 | True | True | 16505/16505 | 1.25851e-09 | 0 |

These measurements distinguish inference changes on identical inputs from physical trajectory differences with identical delivered controls. Differences after feedback diverges can grow substantially. [Per-case trace diagnostics](runtime-trace-check.json)

### Replaying with the recorded versions

A separate clean macOS arm64 environment installed the recorded versions of the principal training and evaluation libraries. It matched the canonical endpoint measurements on **80/80** of the same development flights. The three model-card examples also ran in this environment. The following commands create this optional flight-scoring environment from the repository root.

```bash
uv venv --python 3.13.5 experiments/results/replay-venv
uv pip install --python experiments/results/replay-venv/bin/python -r docs/overnight-data/replay-versions-macos-arm64.txt
experiments/results/replay-venv/bin/python experiments/eval_model.py --model models/overnight_speed_candidate/model.zip --config models/overnight_speed_candidate/config.json --level test:boss --eval-episodes 3 --eval-seed-base 91000000 --out experiments/results/versioned-replay
```

[Exact tested versions](replay-versions-macos-arm64.txt) · [All paired replays](versioned-environment-replays.csv) · [Version-matched summary](versioned-environment.json)

### Final package and lift-kernel cache check

A clean install at the first packaged-model revision reproduced all nine demo
outcomes with both dependency profiles. With the recorded package versions,
two finish times on seed 91000002 differed from the scoring run. Capped PPO
finished at 14,507 s instead of 14,581 s and the general nominee at 11,340 s
instead of 12,121 s. The scoring interpreter reproduced the same differences
using a new compilation cache. Reusing a copy of the original cache on exactly
the same checkout reproduced the original times.

For the general nominee, restoring only the cached lift-limiter specialization
reproduced 12,121 s. Restoring only the thermal field, gust or wind-profile
kernel yielded 11,340 s in each case. The published limiter now compiles at
import with one explicit float64 signature, the flight kernel's arithmetic
mode and disk caching disabled. Replaying the affected capped and general
pilots with a copy of the old cache and an empty cache reproduced the original
times on all six flights. This change affects compilation of the existing lift
formula. All sealed scores refer to their original immutable scoring engines.
[Controlled cache comparisons, binary settings and flight outcomes](lift-kernel-cache-check.json)

The final cold-cache check covered 20 starts for each of four frozen pilots. Strict
float64 arithmetic in the lift limiter with disk caching disabled reproduced all 80
scored endpoints, including elapsed seconds. The enclosing flight step retains its
original arithmetic settings. The earlier package receipt records the pre-fix revision.
[Final 80-flight check](final-shipping-kernel.json) · [Earlier fresh installs](final-package-replays.json)
