# Autonomous PPO flight study

**Use the new model for autonomous replays and retain the current release default.**
The pilot gained four finishes over its sensor-matched parent and saved time on shared
finishes. It gave up three reserve finishes. The evidence for higher completion is
inconclusive. Shifted weather remains the clearest weakness.

## Independent matched test

Each pilot flew the same 120 launches. Both weather regimes had ten launches per family,
with six families each. The scorekeeper verified the launch fingerprints.
A reserve finish requires staying at or above 300 m AGL the entire time. Cost includes
failures and lower is better.

| Pilot | Changing | Shifted | Finished | Reserve | Landouts | Timeouts | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Autonomous PPO** | 45/60 | 16/60 | 61 | 51 | 59 | 0 | 0.7675 |
| Parent with matching sensors | 44/60 | 13/60 | 57 | 54 | 63 | 0 | 0.8073 |
| Original unassisted | 40/60 | 15/60 | 55 | 48 | 65 | 0 | 0.8057 |
| Completion with route guidance | 40/60 | 15/60 | 55 | 48 | 65 | 0 | 0.7647 |
| Hybrid + Route | 49/60 | 24/60 | 73 | 67 | 47 | 0 | 0.7096 |

The closest comparison is the unchanged parent running through the same instrument adapter
(`panel-parent`). The two assisted pilots use external controllers. The table below measures
the autonomous pilot minus each reference. The finish difference uses every launch. Time
differences average over the tasks both finished, with negative numbers indicating a saving.

| Reference | Finish difference in points (95% interval) | Shared finishes | Faster | Elapsed min | Circling min |
|---|---:|---:|---:|---:|---:|
| Parent with matching sensors | +3.3 (−3.3 to +10.0) | 50 | 34 | −9.69 | +1.08 |
| Original unassisted | +5.0 (−2.5 to +12.5) | 48 | 29 | −6.41 | +3.04 |
| Completion with route guidance | +5.0 (−2.5 to +12.5) | 48 | 11 | +11.54 | +8.26 |
| Hybrid + Route | −10.0 (−19.2 to −1.7) | 52 | 23 | +3.70 | −4.85 |

Relative to the sensor-matched parent, the mean elapsed-time ratio had a 95% interval
of 0.89 to 0.98 on shared finishes. The circling difference ranged from −1.85 to +3.86
minutes and the reserve finish difference from −8.3 to +3.3 points. These paired
bootstrap intervals reflect uncertainty across the sampled flights only. Against the
assisted release, the lower finish bounds were −3.3 points in changing weather and
−5.0 in shifted weather. Both miss the −2 point threshold. The pilot also circled longer
on shared finishes in both regimes.

For an independent control check, the [command verifier](../../experiments/check_autonomous.py)
replayed the longest finish and longest landout from each regime (seeds 133160017, 133160009,
134110011 and 134130027). All 49,137 bank and speed command pairs matched at the dynamics
boundary, including 21,476 on final legs.

[All matched flights](test.csv) · [Overall scores](overall.csv) · [By weather](test-summary.csv) · [Paired intervals](pairs.json)

## Which pilot earned the test flights?

The four policies each completed 184 PPO updates, or 1,507,328 transitions. The three
continuations shared initial weights. The fourth learned from random weights with a higher
learning rate. Each used the same training seed, 130110000. All four flew autonomously.
The validation set covered six course families in each of two weather regimes.

| Final policy | Changing | Shifted | Total | 300 m reserve | Deadline cost |
|---|---:|---:|---:|---:|---:|
| Basic cockpit and cloud cues | 12/18 | 8/18 | **20/36** | 17 | **0.7537** |
| Add GPS, energy, lift filtering and performance | 13/18 | 4/18 | 17/36 | 13 | 0.7598 |
| Also add thermal centring | 13/18 | 3/18 | 16/36 | 15 | 0.7932 |
| Random start with all calculations | 0/18 | 0/18 | 0/36 | 0 | 1.0000 |

A finish costs the elapsed fraction of its deadline. A landout or timeout costs 1.
The lowest mean won, with continuous 300 m reserve finishes breaking ties. The
**basic** policy won narrowly on cost. Both richer continuations finished one more
changing-weather flight, then lost ground in shifted skies. This single training seed
doesn't establish whether the calculations help across repeated training runs.
Only the selected final model went on to the independent test.

The diagnostics below repeat 12 of the 36 validation launches. They show why picking a
checkpoint on a small group of flights would be risky. These counts did not select the model.

| Training steps | Basic | Navigation | All calculations | Random start |
|---:|---:|---:|---:|---:|
| 262,144 | 4 | 8 | 5 | 0 |
| 524,288 | 4 | 6 | 5 | 0 |
| 1,048,576 | 7 | 5 | 3 | 0 |
| 1,507,328 | 7 | 5 | 3 | 0 |

[Validation flights](select.csv) · [Final scores](validation.csv) · [Learning curve](learning.csv)

## Catalogue results

These 2,338 starts include familiar seeds and repeated courses under different aircraft
and weather settings. Use them to investigate failure modes. For fair comparisons with
other pilots, use the independent matched test above. Where the old benchmark used
reference weather, this sweep uses changing weather to supply sensed altitude and
variometer data. Both aircraft-response settings exchange kinetic and potential energy.

| Group | Starts | Finishes | Reserve | Landouts | Timeouts |
|---|---:|---:|---:|---:|---:|
| Core | 360 | 186 | 156 | 174 | 0 |
| Stress | 150 | 2 | 2 | 148 | 0 |
| Shifted skies | 210 | 100 | 90 | 110 | 0 |
| Familiar families | 1,248 | 753 | 659 | 495 | 0 |
| Streets and control | 120 | 58 | 50 | 62 | 0 |
| Altered polar and control | 60 | 31 | 24 | 29 | 0 |
| Measured wind and control | 114 | 52 | 41 | 62 | 0 |
| Response at 0.8 m/s² | 32 | 19 | 18 | 13 | 0 |
| Response at 2.0 m/s² | 32 | 19 | 16 | 13 | 0 |
| No lift | 12 | 0 | 0 | 12 | 0 |

The core and stress panels have 30 flights per condition. The pilot finished 30/30
at each of the 250 m and 450 m thermal radii. With 100 m thermals it finished 1/30.
The other stress finish came from the 300 km tasks. The 0.12 and 0.25 thermals/km²
groups and the 6 m/s surface wind group each produced zero finishes. For shifted weather
it finished 30/30 easy tasks and 2/30 with multiple difficulties combined.

The measured Tampa wind profiles yielded 22/57 finishes, compared with 30/57 for the
synthetic wind control. In the independent gallery draw, the 0.5 thermals/km² condition
yielded a single finish in 30 attempts. The corresponding core group had none. The
[simulated flights in the README](../../README.md#watch-the-pilots-fly) show what successful
flights looked like, and the counts beside each GIF indicate how often the pilot succeeded.

[All catalogue flights](sweep.csv) · [Panel scores](panels.csv) · [Each condition](conditions.csv) · [Separate gallery pool](gallery.csv)

## Reproduce the study

Run these from the repository root with the development environment installed. To replay
a single flight with the published model, only the first two commands are needed.

```sh
uv sync --dev
uv run python experiments/full_pilot_bench.py fly --level night:ordinary --sky changing --seed 139110000
```

To retrain, use a fresh checkout of the [study code](../../experiments/full_pilot_train.py).
Save the two published files `model.zip` and `run.json` in `models/autonomous_pilot/` elsewhere
before selection in that checkout. Selection refuses to replace different weights. Use an empty
`experiments/results/full-pilot/` for a new study. Within the same run the flight stages
reuse completed records, so keep the code, settings and inputs fixed. Closed-loop trajectories
may vary across platforms. The [manifest](manifest.json) records runtime versions and SHA-256
hashes of local files, including their line endings.

```sh
uv run python experiments/full_pilot_train.py
uv run python experiments/pilot_learning_curve.py --step 262144
uv run python experiments/pilot_learning_curve.py --step 524288
uv run python experiments/pilot_learning_curve.py --step 1048576
uv run python experiments/full_pilot_bench.py select --workers 19
uv run python experiments/pilot_learning_curve.py
uv run python experiments/full_pilot_bench.py test --workers 19
uv run python experiments/full_pilot_bench.py gallery --workers 19
uv run python experiments/full_pilot_bench.py sweep --workers 19
uv run python experiments/autonomous_replays.py --workers 3
uv run python experiments/full_pilot_report.py
uv run pytest -q
uv run ruff check .
```

Worker counts can be reduced. Each worker uses one CPU thread for Torch. The optional
`full_pilot_bench.py references --workers 5` stage can compute the four comparison pilots
during training. The test command automatically includes those flights. Gallery generation
replays the chosen flights, checks the logged outcomes, then writes the animations and
[flight records](../media/autonomous/cases.json). The report verifies the training records,
launch sets, replay hashes and decoded frames.

## Interpreting this simulation

The network receives eight one-second frames through [PilotPanel](../../experiments/pilot_panel.py).
Each frame has 63 basic channels including a 7 × 7 visual cloud grid, plus 25 slots for
[derived values](../../experiments/pilot_inputs.py). Disabled groups yield zeros. The calculations
can estimate the thermal centre, filter lift and suggest a MacCready speed or final-glide margin.
The actor chooses both controls throughout the flight. Aerodynamic and actuator limits still apply.
The true thermal positions only appear in the replay. The measured-wind tasks use recorded Tampa
profiles with generated lift and courses. All results describe simulator flights.

[Selection protocol and seed ranges](protocol.md) · [Checkpoint settings](selection.json) · [Packaged model](../../models/autonomous_pilot/)
