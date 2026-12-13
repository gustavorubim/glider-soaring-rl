# Full-budget autonomous flight protocol

The learning budget is 184 complete PPO rollouts of 8,192 simulator transitions per run. All four pilots get 1,507,328 transitions and a single common training seed (130110000). Each has four simultaneous training environments with one Torch thread per worker. A shared seed aligns initialization of the environment generators. Later courses may diverge when episode durations differ.

| Run | Initial policy | Enabled calculations | Learning rate |
|---|---|---|---:|
| scratch | Random | All four groups | 0.0001 |
| basic | Unassisted checkpoint | No added group | 0.00001 |
| instruments | Unassisted checkpoint | All four groups | 0.00001 |
| navigation | Unassisted checkpoint | GPS and energy, filtering, performance | 0.00001 |

All use eight 88-channel frames, the same simulator physics, shifted currhard task generator, six epochs per rollout, batch size 256, gamma 0.995 and the existing energy reward. Inactive feature slots are zero. The three continuations start from the same actor and critic, with added weights zeroed. Each optimizer starts fresh. The scratch run has a different initialization and learning rate. This compares recipes, without isolating the effect of initialization. All bank and speed commands come from the learned policy for the entire task. Simulated actuator and aerodynamic limits still apply.

## Selection and scoring

1. At steps 262144, 524288 and 1048576, score 12 diagnostic courses drawn from validation. Include the same courses at the end. No early stopping or intermediate checkpoint promotion.
2. Score the four final models on 36 validation courses. Use three launches in each of six families for both changing and shifted weather, with seed bases 131110000 and 132110000. Select the lowest mean elapsed fraction of the task deadline, assigning 1 to every failure. Break ties by more continuous 300 m reserve finishes. Package this final checkpoint and record its hash before test scoring.
3. Evaluate the frozen model on 120 independent launches from seed bases 133110000 and 134110000. Compare it with the original unassisted pilot, the same weights with the new sensor adapter (panel-parent), packaged completion with route guidance, and the Hybrid + Route research baseline. The references can run before the new checkpoint freezes. Every matched task must have the same launch fingerprint. Panel-parent isolates the benefit of continued learning under the new sensor conditions. Route and completion include external control.
4. Replay the benchmark catalogue via experiments/benchmark.py. All 2,338 starts retain the catalogue seed and task family. Use changing weather for legacy reference launches to supply the new pilot with sensed altitude and gross vario. Keep energy exchange on. For the paired aircraft cases vary the commanded acceleration limit between 2.0 and 0.8 m/s². These adaptations make legacy headline percentages unsuitable for direct comparison. The 17 original condition buckets each have 30 starts. Familiar seeds are repeated historical scenarios. The no-lift control must have no finishes.
5. Draw a separate gallery pool of 30 flights in each of nine conditions from bases 136110000 + 10000 × condition index. Choose the finish closest to the median successful duration, then the lower seed. If no task finishes, show the median-duration attempt and label its outcome. Re-simulate all nine choices with the frozen checkpoint, matching the scorecard fingerprint, outcome, waypoint count, elapsed time, circling and reserve status. Synthetic thermal positions and strengths are drawn only for the viewer. The replay slows to one simulated second per frame during the strongest positive 48-second height gain with at least one net turn, if present.

The independent audit checks task order, altitude, time, motion, lift limits and energy conservation. All failures count in the headline scores. Shared time comparisons restrict to tasks both pilots finish. Paired uncertainty uses the repository's condition-stratified bootstrap with 6,000 samples and an exact paired sign test. These intervals describe the evaluated policies and weather draws. One training seed per recipe cannot establish training stability.

The existing promotion rule requires lower paired 95% bounds above −2 points for finishes and reserve finishes in both fresh weather panels, plus consistent time and circling improvements. This study packages an independent autonomous model. Changing the existing release default is outside this run.
