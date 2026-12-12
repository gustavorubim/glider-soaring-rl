# Long-course curriculum pilot

Question: can a policy that already knows how to use drifting thermals preserve that skill when the
course is longer than the training distribution? The comparison keeps the reward, sensors, code,
PPO settings, initialization, training budget and evaluation cases fixed. Only the distribution of
training-course lengths changes.

- **Initializer:** PR #9's published course-frame cloud-map model, identical weights to the original
  cloud-map agent, with the course-relative wind configuration.
- **Control:** original curriculum, 30–150 km.
- **Long-mix:** half of resets sample 175–300 km instead of 30–150 km. Width, wind, encounter-rate
  distributions, vario, estimated wind and thermal drift are unchanged. The usual distance-scaled
  deadline still applies, including the existing maximum; we did not impose the historical 2-hour
  stress target or add a timeout penalty.
- **Preliminary:** one optimizer seed (310) per arm, CPU, 131,072 transitions per arm, from the
  same weights. This is independently executed warm-start training, not training from scratch.
- **Evaluation:** four new development tasks per bucket (200 km, 300 km, realistic, 250 m width,
  450 m width), shared by all three models. These are not the published 510-task cases and are not
  grounds for claiming a new champion. No checkpoint selection on these seeds.
- This branch is stacked on PR #9 so that the shared observation dependency isn't reimplemented.
  It imports no PR #10 code or weights, and does not repeat its potential, cap or timeout work.

## Reproduce

Run from the repo root. Use an unused output directory for each command. For small comparisons,
the stock CPU pipeline is enough; pin dependencies reported with the test results if comparing
exact flight outcomes across machines.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
OUT=experiments/results/long-study
uv run python experiments/long_course_study.py --arm control --out "$OUT/control"
uv run python experiments/long_course_study.py --arm longmix --out "$OUT/longmix"
uv run python experiments/long_course_eval.py --model-dir models/cloud_map_agent_course --out "$OUT/eval-init"
uv run python experiments/long_course_eval.py --model-dir "$OUT/control" --out "$OUT/eval-control"
uv run python experiments/long_course_eval.py --model-dir "$OUT/longmix" --out "$OUT/eval-longmix"
uv run python experiments/long_course_report.py "$OUT"
uv run pytest
```

The experiment evaluator records actual termination and ordered turnpoints before the vector
environment resets, saves the seed lists and checkpoint hashes, and refuses existing output
directories. The report rejects mismatched/duplicate seeds and mismatched realized conditions.
Training episode returns are not directly comparable across the two curricula.

## Result: December 12, 2026

| Development bucket | Frozen #9 | Stock fine-tune | Long-mix fine-tune |
|---|---:|---:|---:|
| km_200 | 1/4 | 1/4 | 1/4 |
| km_300 | 1/4 | 1/4 | 0/4 |
| boss | 1/4 | 1/4 | 2/4 |
| width_250m | 4/4 | 2/4 | 3/4 |
| width_450m | 4/4 | 3/4 | 2/4 |
| overall | 11/20 | 8/20 | 8/20 |

No finish gain for the curriculum intervention relative to the equal-budget control (four
discordant wins each), and both fine-tunes lose three finishes to the frozen initializer. On
200–300 km tasks combined, long-mix finishes 1/8 versus 2/8 for both references. Wide-thermal
timeouts return in both fine-tunes even though this study made no reward changes: 0 for frozen
and 3 for each fine-tune across eight wide-thermal tasks. Long-mix has 8 land-outs and 4 timeouts
across 20, versus 9 and 3 for the stock fine-tune. The favorable 218 km replay (seed 820310) is
illustrative, not representative. Do not promote either checkpoint or extrapolate to 3M steps.

CPU runtime: 90.75 s for the stock arm and 98.2 s for long-mix; 131,072 transitions each.
Python 3.12.16, PyTorch 2.9.1+cpu, Stable-Baselines3 2.7.1, NumPy 2.5.5, Gymnasium 1.2.3.
The first evaluation processes hit the wall cap; only missing seed rows were rerun with the
same frozen models and settings. The resulting paired set is complete (20 per arm). Seed rows,
model and config hashes, and training rollout logs are in [long-course-data](long-course-data/).
