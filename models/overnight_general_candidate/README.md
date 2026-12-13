# Overnight general candidate

Frozen checkpoint `terminal_clearance_strong.s7902.k500000`. **Research candidate only.**

It finished 220/360 core tasks and 92/210 shifted tasks. The packaged configuration uses whole-route final-glide guidance.

Run three demonstration flights from the repository root.

```bash
uv run python experiments/eval_model.py --model models/overnight_general_candidate/model.zip \
  --config models/overnight_general_candidate/config.json --level test:boss \
  --eval-episodes 3 --eval-seed-base 91000000 --out experiments/results/general-candidate-demo
```

Archive SHA-256 `981caf29aed496492a916f92636d5d9db6ff7a4ce5d426bf307cfdb8aa91dc43`. The configuration records the parent checksum and the training and deployment sky settings.

[Final comparisons](../../docs/overnight-data/decision.md) · [Clearance exposure](../../docs/overnight-data/clearance.md) · [Training recipe and ancestry](../../docs/overnight-data/reproduce-selected.md)
