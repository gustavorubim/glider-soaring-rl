# Cockpit pilot

An opt-in simulator pilot. The frozen [autonomous PPO](../autonomous_pilot/)
provides bank and airspeed commands each second. Every four seconds the
SAC policy in `model.zip` chooses an adjustment. The limits are 0.055
for bank and 0.16 for speed on normalized actions, clipped to the aircraft
command range. Both components are neural policies. No route override,
preflight selector, future thermal field or external guidance is used.

```bash
uv run python experiments/pilots.py compare --panel demo --out paired-demo
uv run python experiments/eval_model.py --agent cockpit --level night:ordinary --eval-episodes 1 --out experiments/results/cockpit-demo
```

## Inputs

The SAC policy reads 116 values. The first 107 are the visual
[flight computer channels](../../docs/cockpit-study/instruments.md),
including time-limited instrument packets, estimated wind, aircraft polar,
MacCready setting and speed, glide margins, centering history and cloud cues.
The next two are the current PPO commands. The final seven are normalized
forecast wind components, boundary layer depth, cloudiness, heat, task
distance and deadline. On the legacy simulator the five weather values
are development means. The separate wind EKF and stochastic solver remain
research tools. [Exact order and model hashes](run.json)

## Which checkpoint?

The [median validation representative](../../docs/day-study/representatives.json)
for balanced-replay SAC was seed 323000000. Its archive matches the
[original lock](../../docs/day-study/validation.json). The [paired scores](../../docs/day-study/paired.csv)
show this individual checkpoint, alongside two other training seeds.

| Matched starts | Autonomous finishes / reserve | Cockpit finishes / reserve |
|---|---:|---:|
| Validation, 16 | 3 / 1 | 2 / 1 |
| Forecast test, 48 | 27 / 17 | 35 / 25 |
| Historical families, 48 | 25 / 21 | 31 / 26 |
| Compact weather, 24 | 17 / 11 | 18 / 15 |

Reserve requires a finish while remaining at or above 300 m throughout.
Only two forecast dates contribute to the primary test. The three-seed
average was 31.7/48 finishes. The validation loss is one reason to keep
the [existing default](../autonomous_pilot/).

To continue this line of research, use
`experiments/pilots.py train --strategy residual --algorithms sac-balanced`
with a new run name. For the exact original seeds and protocol see the
[study log](../../experiments/EXPERIMENTS.md#six-phase-day-and-controller-study).
