# Packaged pilots

The [world pilot](world/) is recommended for new work. Use `world/no-map.pt` for completion, `world/wide.pt` as the faster comparison and `world/pilot.pt` for the 2026 test. It sees only what a real cockpit could supply, and it has its own
simulator and tools. Everything below describes older pilots.

The [cockpit pilot](cockpit_pilot/) is recommended for cockpit experiments.
It combines the frozen autonomous motor
with balanced-replay SAC and simulated flight computer inputs. Use
`--agent cockpit` or [compare both references](../experiments/README.md#active-training-and-comparison-workflow).

The [autonomous pilot](autonomous_pilot/) is the default for `eval_model.py` and
`eval_suite.py`. It uses its own 88-channel sensor adapter. Run
`uv run python experiments/full_pilot_bench.py fly` from the repository root. See the
[training and flight study](../docs/full-pilot/README.md) for the selection rule and tests.

The [research archive](research/) contains the three trained seeds each of
Mixed and Strategic PPO. Run `uv run python experiments/verify_checkpoints.py`
to check both packaged pilots and all six managers against the original
hashes and replay one matched simulator flight per checkpoint.

The release evaluator loads each model together with its saved configuration and flight controller.
Use `--agent completion` for the eight-frame pilot with route guidance and `--agent cruise` for
the clearance-trained alternative. The `baseline` and `unassisted` profiles isolate upgrades from
the capped parent and the effect of route guidance. See the [release benchmark](../README.md#benchmark)
and [clearance training lineage](overnight_general_candidate/reproduce-selected.md).

## Historical checkpoints and scores

The tables below record the simulator and selection conditions used at the time of each study.
The release benchmark reruns the selected weights on the integrated aircraft.

Each folder holds a Stable-Baselines3 PPO checkpoint (`model.zip`) and the `config.json` of the
run that produced it. The config sets the observation layout (egocentric, 4-frame stack, wind,
cloud map), so pass it to every evaluation script.

| Folder | What it is | Inputs | Size |
|--------|------------|--------|------|
| `cloud_map_agent/` | Phase 3 agent, trained for the realistic sky (132 core / 8 stress) | vario, rough wind estimate, 7 x 7 cloud map | 3.2 MB |
| `cloud_map_agent_course/` | Same weights as `cloud_map_agent`, wind inputs read in the course frame (no retraining); 171 of 510 held-out sweep tasks against 140 (158 core / 13 stress) | vario, rough wind estimate along / across the course, 7 x 7 cloud map | 3.2 MB |
| `cloud_map_agent_ft/` | `cloud_map_agent_course` fine-tuned for 500k steps on harder skies with a wind-aware potential (run o22 seed 0); 204 of 510 held-out sweep tasks against 140, but slower in wide thermals (185 core / 19 stress) | as `cloud_map_agent_course` | 3.2 MB |
| `cloud_map_agent_cap/` | Course-frame fine-tune with the potential capped at final glide (run o25 seed 1, 750k steps), picked on hard and easy validation skies; 227 of 510 held-out sweep tasks against 140, and no wide-thermal timeouts (211 core / 16 stress) | as `cloud_map_agent_course` | 3.2 MB |
| `cloud_map_agent_fs8/` | Eight-frame checkpoint. `cloud_map_agent_cap` widened to 8 stacked frames (older 4 start at zero weight) and fine-tuned with the same recipe (run o55 seed 0, 1M steps); 251 of 510 held-out sweep tasks (231 core / 20 stress) | as `cloud_map_agent_course`, over 8 frames | 4.8 MB |
| `general_agent/` | Earlier general agent (phase 2, run g4 at 3.5M steps) | exact lift at the glider, exact wind | 2.0 MB |

Core is the 12 realistic held-out buckets (360 tasks) and stress the other 5 (150 tasks); see
[docs/task_review.md](../docs/task_review.md). A scripted thermalling pilot scores 91 / 1.

All are MLP policies (256, 256) over stacked egocentric frames (8 for `cloud_map_agent_fs8`, 4 for the others). `cloud_map_agent` is run
`f1_from_r3` seed 1 at 250k steps; it was picked on 50 validation tasks in the realistic sky
(seeds 25000 to 25049), where it finished 26. Its lineage is in the README and in
[experiments/EXPERIMENTS.md](../experiments/EXPERIMENTS.md#phase-3-realistic-sky-and-partial-observability).
`sweep.csv` beside it holds its results on the held-out condition sweep.

## Run an agent

The historical commands below use `cloud_map_agent`. The current named profiles also select their flight controller. `--set core` and `--set stress` run the two benchmark sets.

```bash
# 30 held-out tasks in the realistic sky, with trajectories for plotting
uv run python experiments/eval_model.py --model models/cloud_map_agent/model.zip \
    --config models/cloud_map_agent/config.json --level test:boss \
    --eval-episodes 30 --eval-seed-base 39000 --trajectories --out results/boss

# The full condition sweep (density, thermal width, wind, task length)
uv run python experiments/eval_suite.py --model models/cloud_map_agent/model.zip \
    --config models/cloud_map_agent/config.json --episodes 30 --out results/sweep \
    --buckets boss dens_2 dens_1 dens_0.5 dens_0.25 dens_0.12 width_100m width_250m width_450m \
              wind_0 wind_2 wind_4 wind_6 km_50 km_100 km_200 km_300

# README GIFs from that sweep
uv run python experiments/sweep_gifs.py --suite results/sweep --out docs/media/phase3
```

The sensors are part of the level, so the same model can be run with exact readings for
comparison: `--lift-sensor exact --wind-sensor exact`.

Training checkpoints, logs and evaluation outputs live under `experiments/results/`, which
git ignores.

## PR 14 performance candidates

| Folder | Weights | Evaluation |
|---|---|---|
| `flight_review_warmstart/` | Published capped policy fine-tuned for 250k steps with the revised aircraft, capped reward and terminal deadlines (seed 1) | Highest completion count among four warm starts on 80 separate validation flights |
| `flight_review_clean/` | The clean README chain from the phase-2 general agent through r3, f1 and the 750k capped checkpoint | Step counts fixed before the benchmark |

Both folders contain the exact policy archives used for the full PR sweeps. The packaged configs
record the selected step and use repository-relative output paths. Each policy takes the same
four-frame egocentric input as the incumbent. Use separate results directories when comparing
checkpoints and simulator revisions. [Paired performance scorecard](../docs/flight-review-data/scorecard.md)
