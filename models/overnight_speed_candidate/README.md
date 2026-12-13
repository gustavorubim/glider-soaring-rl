# Overnight speed candidate

This PPO checkpoint continues the capped pilot on the original `currhard` training distribution. The saved deployment configuration adds whole-route final-glide guidance. The checkpoint was frozen before the final comparison.

On sealed tasks this checkpoint finished **193/360 core** courses and **89/210 shifted** courses. Capped PPO finished 210 and 88 respectively. The speed candidate took 3.1% less time and circled 4.1 fewer minutes on their 155 shared core finishes, but landed out 167 times versus 148 for capped. On shifted tasks it preserved the 300 m reserve on 86 finishes, versus 75 for capped and 84 for warm. The warm reference completed 93 shifted courses. [Core benchmark](../../docs/overnight-data/heldout-core.json) · [Shifted benchmark](../../docs/overnight-data/heldout-general.json)

On the 80 development ranking flights it finished 45, landed out 35 times, and completed 38 flights while remaining above 300 m throughout. Capped PPO with the same guidance finished 38 and preserved reserve on 34. On their 32 shared finishes the speed candidate took 4.2% less time and circled 5.9 fewer minutes on average. The two predeclared training repeats finished 45 and 37. Their shared-finish time ratios to the capped reference were 1.032 and 0.993. Neither repeat reproduced both the selected checkpoint’s higher completion and shorter time. [All four training seeds](../../docs/overnight-data/speed-repetition-ranking.json) [Nomination and hashes](../../docs/overnight-data/speed-nomination.json)

The final assessment is **research candidate only**. [Decision and complete flight comparisons](../../docs/overnight-data/decision.md)

## Fly the checkpoint

From the repository root, run the packaged model on three development flights.

```bash
uv run python experiments/eval_model.py \
  --model models/overnight_speed_candidate/model.zip \
  --config models/overnight_speed_candidate/config.json \
  --level test:boss --eval-episodes 3 --eval-seed-base 91000000 \
  --out experiments/results/speed-candidate-demo
```

The command writes one row per flight with the terminal outcome. Add `--speed-guidance off` to fly the learned policy alone on the same seeds.

Seven of the 45 ranking finishes dipped below the target reserve, compared with
four of 38 for the capped reference. The longest uninterrupted low spell on a
speed-candidate finish lasted 704 seconds. [Paired clearance measurements](../../docs/overnight-data/ranking-clearance.json)

The packaged archive was checked through this command. The first flight finished in
10,287 simulated seconds. The second and third landed out at 7,260 and 11,703 seconds.
These three flights check the package and command; the performance comparison uses
the separately identified ranking and final panels.

A fresh checkout also ran `uv sync --dev` and this exact model-card command.
All three demonstration CSV rows matched the original run. In a wider comparison
using four pilots and 20 development starts each, all 80 starting fingerprints
matched and 79 terminal outcomes matched across the two software environments.
An isolated installation of the recorded dependency versions matched endpoint
measurements on all 80 flights.
[Versions, cases and numerical comparison](../../docs/overnight-data/runtime-replay.md)

## Training provenance

The source commit was `d198b4ca00f5848f893c3faa0d9d3ebb789c6776`. In a clean checkout of that revision, this command produces the intermediate archive at `experiments/results/speed-reproduction/control/seed711/ckpt/model_375000.zip`.

```bash
uv run python experiments/run.py --name control --seed 711 \
  --out experiments/results/speed-reproduction --algo mlp --obs ego --frame-stack 4 \
  --ego-wind --cloud-map --wind-frame course --energy-ld 34 --energy-wind --phi-cap 0 \
  --level currhard --init-model models/cloud_map_agent_cap/model.zip \
  --lr 1e-5 --ent-coef 0 --n-epochs 10 --n-steps 2048 --clip-range 0.2 \
  --eval-level test:boss --timesteps 750000 --eval-every 125000 \
  --eval-episodes 2 --eval-seed-base 25000 --save-evals --threads 1
```

The shipped archive has SHA-256 `abe265e0a25ca931644f5f4a48fb68de8ddf8a765899d7a2f7b25e0574757992`. SB3 archive metadata and training results can vary between environments.
