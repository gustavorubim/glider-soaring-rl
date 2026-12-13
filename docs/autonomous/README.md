# Autonomous pilot inputs

In this experiment PPO flies every second of the task, from launch to the last waypoint. Its two outputs are normalized bank and speed requests. The simulator applies its ordinary actuator and aerodynamic limits. No route planner, final-glide controller, bank filter, thermal tracker or advisory model can substitute a command. Existing packaged profiles retain their own behavior.

## Training and evaluation

From the repository root in the project environment, run the matched screen with

```sh
python experiments/autonomous.py compare --name cockpit-v1 --groups none all sensors+filter+performance --workers 15
python experiments/check_autonomous.py experiments/results/autonomous/cockpit-v1/flights-122110000-1.csv
```

Use `train` to generate only checkpoints or `evaluate` with the same run name, groups and training seeds to score saved models. Evaluation uses the saved instrument settings. Use a fresh name for each design. Choose disjoint `--base` values for subsequent panels. Each panel has six task families and `--per-family` sets the number of courses per family. The shifted panel starts one million seeds above the changing panel. Set `--no-visual` to exclude synthetic clouds or `--outages` to hold the atmospheric packet for five seconds every 90 s during both training and evaluation.

The trainer starts from the unassisted profile's frozen weights, expands each of eight frames with zero input weights, and uses a fresh optimizer. Training uses shifted currhard, energy exchange, four environments, 2,048 steps per rollout per environment, six epochs, batch 256, gamma 0.995 and a 0.00001 learning rate. Step budgets must be multiples of 8,192. The default 65,536 steps are a smoke test for learning, not a full training budget. Artifacts and model digests are saved under `experiments/results/autonomous/<name>`.

## Observation contract

The [simulator adapter](../../experiments/pilot_panel.py) discards the engine's observation. It supplies an immutable frame containing indicated instruments, declared task geometry and an optional 7 × 7 noisy cloud picture. The policy never receives thermal coordinates, true lift, future weather or ideal wind. Task waypoint transitions and clock are assumed current. Simulated sensors assume heading and attitude are available. This is a synthetic pilot view, not a validated cockpit data feed.

The adapter uses the existing delayed gross and netto vario, barometer and biased wind estimate. Independent 1 Hz Gaussian noise approximates GPS position (3 m per axis), GPS velocity (0.17 m/s per axis), true airspeed (0.35 m/s), heading (0.035 rad), bank (0.018 rad) and turn rate (0.009 rad/s). These are modeling choices. Thermal estimates use historical readings. The nominal polar stays fixed even if the simulator changes its actual drag.

The [pipeline](../../experiments/pilot_inputs.py) preserves 63 original channel positions. It appends 25 slots. The same layout is used for every mask so a change in feature count cannot explain a difference between pilots.

| Group | Slots | What the pilot can learn from |
|---|---:|---|
| Base | 63 | Relative waypoint bearing, distances, time remaining, height, vario, airspeed, attitude, course wind and optional visual cloud cues |
| sensors | 6 | GPS velocity relative to course, energy height, freshness, sample age and cloud availability |
| filter | 5 | Kalman lift, trend, innovation and smoothed along-course and cross-course wind |
| thermal | 5 | Wind-corrected lift centroid, recent weight, mean gross climb and signed turns |
| performance | 9 | MacCready estimate, expected climb, next and finish margins, feasibility and outbound leg geometry |

`none` retains the base, `all` activates every group, and a plus-separated list activates individual groups. Each frame has 88 channels, giving 704 inputs to the policy. Disabled groups are zero. Stale readings carry their sample tick. Missing visual input is an empty tuple. An empty sky and an absent cloud feed can be distinguished when the sensors group is active.

### Adding a calculation

Append a factory to `GROUPS` in pilot_inputs.py. It receives a nominal polar and returns a new calculator for each episode. Declare a tuple of unique, stable channel names and return the corresponding normalized values from `read(frame)`. For example, a one-channel ground speed calculation would look like this inside that module.

```python
class GroundSpeed:
    names = ("gps_speed",)

    def read(self, frame):
        panel = frame.panel
        return (math.hypot(panel.gps_e, panel.gps_n) / 40,)

GROUPS["groundspeed"] = lambda polar: GroundSpeed()
```

Run a fresh comparison with `--groups none groundspeed`. Reuse existing course seeds only for development. The engine never enters this interface. Episode resets create new calculator instances, and channel names, frame width and checkpoint digests are checked on reload. Adding a group changes the model width and requires new runs. See [isolation and command tests](../../tests/test_autonomous_inputs.py).

## First autonomous screen

Three training seeds flew the same 12 courses for each mask. The resulting 108 flights cover 616,434 seconds of policy control. They are repeated trials over 12 distinct tasks, not 108 independent courses. The screen compares observation sets in the absence of external guidance. It does not compare against assisted Route or qualify a release.

| Added groups | Finished / 36 | Reserve finishes | Landouts | Timeouts | Mean deadline cost |
|---|---:|---:|---:|---:|---:|
| None | 19 | 17 | 17 | 0 | 77.8% |
| Sensors, filter, performance | 19 | 18 | 17 | 0 | 79.6% |
| All four | 17 | 16 | 19 | 0 | 81.1% |

A reserve finish stays at or above 300 m for the whole task. Deadline cost is elapsed time divided by the course limit, charging a full limit for failure. Lower is better. The three-group variant finished 9, 6 and 4 courses by seed, compared with 5, 6 and 8 for the basic panel. One strong training run would give a misleading impression. Keep the masks available for further training. No default profile changed.

The replay checker loaded the shortest finish for each mask and verified exact command equality at the aircraft dynamics function. The results below include every second of the final leg. The physical endpoints, minimum altitude and course fingerprints reproduced.

| Mask | Course | Matched command pairs | On final leg |
|---|---:|---:|---:|
| All | 122150000 | 3,823 | 306 |
| None | 122140002 | 3,914 | 1,429 |
| Sensors, filter, performance | 123130000 | 3,773 | 354 |

[All simulated flights](flights.csv) · [Model checksums and channel layout](manifest.json)
