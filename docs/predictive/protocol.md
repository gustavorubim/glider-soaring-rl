# Predictive cockpit training

Freeze before inspecting validation. Preserve the packaged autonomous policy
and the cockpit study. Each new pilot starts with the packaged weights,
zeroed new inputs and exactly the same 107 measured and calculated features
including synthetic clouds. The policy commands both bank and speed at 1 Hz.
Keep the aircraft, reward and PPO budget fixed. Solver targets and future
labels are training aids only. No runtime steering or future inputs.

| Method | MacCready speed pretraining | Auxiliary prediction during PPO |
|---|---|---|
| practice | off | off |
| solver | on | off |
| predict | off | on |
| combined | on | on |

Generate 72 independent teaching flights with the original network on
cockpit packets and another 24 for diagnostics only. Sample every five
seconds. Use pilot-indicated energy height to predict the best 20 s
energy climb rate within 120 s, whether it reaches 1 m/s, and net
energy change per second. Omit incomplete horizons. Also predict reaching
the next declared point with indicated altitude continuously at least
300 m, using readings through the waypoint change or the last preterminal
observation. These labels describe trajectories of the parent. They do
not measure the counterfactual value of a turn.

For solver pretraining, supervise speed on straight flight with a valid
target, after task start and with at least 600 m indicated height above
the flat surface. Blend the displayed target halfway with the parent
request. Preserve bank and other speed requests. The auxiliary model
shares the actor representation and trains between PPO updates on
the same teaching archive. Constrain the change to the current action
distribution during each auxiliary pass. Compare held-out predictive
error with detached heads trained on the controls. Probe zero versus
3 m/s manual MC on fixed histories and in closed loop.

Train three paired seeds (195110000, 195120000, 195130000), 262,144
PPO steps each, shifted currhard, one Torch thread per CPU worker. Use
the benchmark task sampler, independent physical audit and changing and
shifted weather panels. The six family bases start at 191110000 for
teaching, 193110000 for probes, 196110000 for validation, 198110000
for test and 200110000 for stress, adding 1000000 for shifted. Use
6, 2, 3, 10 and 1 course per panel and family respectively. No overlap
between stages. Freeze all checkpoints before scoring.

Rank the three experimental methods by mean deadline cost on validation
(36 launches), breaking ties by more reserve finishes then name. Lock
the median validation seed of each method. Compare all models on the
same 120 unseen test courses. Cost equals elapsed / deadline for a finish
and one for failure. A reserve finish never falls below 300 m. Keep the
previous twelve checks. Require lower cost than baseline and practice,
lower 95% confidence bounds above −2 percentage points for both completion
and reserve in each panel versus baseline, faster shared finishes and
less circling in each panel, and no loss of finishes or reserve for the
locked individual versus baseline. Use 6,000 crossed paired resamples of
training seed and course stratified by family and panel (156110000).
Only a pass warrants independent confirmation. Do not promote based
on diagnostics or substitute the best test seed.

Use the locked representatives in 12 stress scenarios to compare default,
manual zero, manual high and missing MC. Treat diagnostic shifts, combined
versus individual effects and any historical weather transfer as exploratory.
