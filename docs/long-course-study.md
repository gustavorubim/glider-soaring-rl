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
