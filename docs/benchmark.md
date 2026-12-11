# Training throughput on the workstation

Measured on 2026-12-11 on Gustavo's PC: Intel i7-13700F (8 performance + 8 efficiency cores,
24 threads), NVIDIA RTX 4070 12 GB, Windows 11. Throughput is environment steps per second,
including the PPO update. Scripts are in `experiments/bench/`.

![Throughput by setup](media/benchmark.png)

## Summary

| Pipeline | Fastest setup | Total steps/s |
|---|---|---|
| Current: MLP PPO, `experiments/run.py` (1 torch thread, 4 envs per run) | **8 runs side by side, CPU only** | **about 6,700** |
| Original: recurrent PPO, `soaring_rl.rl.PPOTrainer` (LSTM) | 2 GPU runs side by side, 12 envs each | about 806 |

The two pipelines differ by almost 10 times. The current agent's small MLP gains nothing from
the GPU, so train it on the CPU with about one run per performance core.

## Current pipeline: `experiments/run.py`

Fine-tuning `models/cloud_map_agent` on `--level curr` (4 envs, n_steps 2048, 10 epochs, 1 torch
thread), 49k steps per run, all runs started together (`experiments/bench/probe_mlp.sh`).
`train_sps` excludes evaluation time.

| Runs side by side | Per run | Total |
|---|---|---|
| 1 | 1,039 | 1,039 |
| **8** | **800 to 876** | **6,694** |
| 14 | 416 to 452 | 6,093 |
| 20 | 276 to 303 | 5,813 |

Past 8 runs the total falls: the efficiency cores and hyper-threads add contention, not
throughput. Evaluation workers count against the same 8 slots.

## Original pipeline: recurrent PPO (`PPOTrainer`)

`experiments/bench/bench_recurrent.py` times rollout and update separately on the 50 km task
(n_steps 2048, batch 256, 5 epochs). Several runs side by side were timed over a common
10-minute window, all stopping at one shared deadline (`run_window.ps1`, `bench_recurrent_window.py`,
`analyze_window.py`), because runs of unequal speed otherwise finish at different times and
inflate the sum.

One run, GPU, by number of envs: 226 (1), 278 (2), 341 (4), 364 (8), 393 (12), 433 (16), 449 (24),
425 (32). 16 envs with batch 4096: 462. CPU only, 8 envs: 180 (default threads), 214 (4 threads).

| Several runs side by side (runs x envs) | Total | Per run | Notes |
|---|---|---|---|
| **2 GPU x 12** | **806** | **403** | 10-min window; fastest per run at the top total |
| 3 GPU x 8 | 806 | 268 | 10-min window (773 and 786 in shorter tests) |
| 3 GPU x 8 + 3 CPU x 4 | 835 | GPU 138, CPU 141 | GPU runs completed only 2 to 3 iterations; within noise |
| 2 GPU x 12 + 6 CPU x 4 | 743 | GPU 113, CPU 86 | |
| 2 GPU x 12 + 3 CPU x 4 | 716 | GPU 135, CPU 148 | |
| 4 GPU x 6 | 719 | 180 | single timed iteration |
| 6 / 8 / 12 GPU runs | 649 / 547 / 517 | | single timed iteration |
| 4 / 6 / 8 / 12 CPU-only runs | 563 / 581 / 525 / 516 | | single timed iteration |

Adding CPU-only runs halves the speed of the GPU runs, so mixing gains nothing. The machine was
only 20 to 35% busy in every setup: each run is limited by its own Python main thread
(small-batch LSTM updates are launch-bound), not by total core or GPU capacity.
