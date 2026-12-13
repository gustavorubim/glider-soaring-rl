# Reproducing the selected policy

Checkpoint `terminal_clearance_strong.s7902.k500000`, SHA-256 `981caf29aed496492a916f92636d5d9db6ff7a4ce5d426bf307cfdb8aa91dc43`. The stages below are in dependency order. The archive hash identifies the shipped file. The policy-state hashes identify its learned parameters.

Set `RUN` to a new output directory and run these commands from a clone containing the experiment commits. Use Python and package versions recorded in [the lineage record](training-lineage.json). Keep each command's environment count and random seed. Library builds can affect numerical results.

```bash
git fetch origin refs/pull/16/head
mkdir -p "$RUN/snapshots"
git worktree add --detach "$RUN/snapshots/audit_v1" e7b5f05f1540f5f93228e0f9724f069415c57939
git worktree add --detach "$RUN/snapshots/learn_v2" 21cbaa65da89a9791e56fa2170f259d78626d71d
git worktree add --detach "$RUN/snapshots/safe_mission_v1" 44bc3f1df95148b2a01a37a8231a7983f047459d
```

### committed artifact · model.zip

Expected artifact `$RUN/snapshots/audit_v1/models/cloud_map_agent_cap/model.zip`. SHA-256 `75927b4b67aaa46d0db849ac5cd1245161aaeaf3e062cf24e240dbf31302969a`.

### PPO · model_500000.zip

Expected artifact `$RUN/trials/g03_slow_discount/seed1030/ckpt/model_500000.zip`. SHA-256 `6a9dbb1d0023eaa91cba0be0af637c893cfa9fa6875eca5fcd806e1b721185c0`.

```bash
(cd "${RUN}"/snapshots/learn_v2 && python -u experiments/run.py --name g03_slow_discount --seed 1030 --out "${RUN}"/trials --algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map --wind-frame course --energy-ld 34 --energy-wind --phi-cap 0 --ent-coef 0 --n-epochs 8 --n-steps 2048 --clip-range 0.2 --target-kl 0.015 --eval-level night:ordinary --eval-every 125000 --eval-episodes 2 --eval-seed-base 25000 --save-evals --threads 1 --level night:departure --sky-profile changing --init-model "${RUN}"/snapshots/audit_v1/models/cloud_map_agent_cap/model.zip --timesteps 500000 --gamma .9985 --lr .000008 --finish-bonus 500 --pilot-memory)
```

### PPO · model_500000.zip

Expected artifact `$RUN/trials/terminal_clearance_strong/seed7902/ckpt/model_500000.zip`. SHA-256 `981caf29aed496492a916f92636d5d9db6ff7a4ce5d426bf307cfdb8aa91dc43`.

```bash
(cd "${RUN}"/snapshots/safe_mission_v1 && python -u experiments/run.py --name terminal_clearance_strong --seed 7902 --out "${RUN}"/trials --algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map --wind-frame course --energy-ld 34 --energy-wind --phi-cap 0 --ent-coef 0 --n-epochs 8 --n-steps 2048 --clip-range 0.2 --target-kl 0.015 --eval-level night:ordinary --eval-every 125000 --eval-episodes 2 --eval-seed-base 25000 --save-evals --threads 1 --level night:balanced --sky-profile mixed --init-model "${RUN}"/trials/g03_slow_discount/seed1030/ckpt/model_500000.zip --timesteps 500000 --pilot-memory --speed-guidance route --gamma 1. --gae-lambda .9995 --n-steps 4096 --n-epochs 6 --fresh-critic --critic-warmup 1 --mission-objective potential --lr .000006 --mission-clearance-weight 0.7)
```
