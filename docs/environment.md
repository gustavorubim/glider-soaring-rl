# Simulation environment

`soaring_rl.envs.SoaringEnv` is a Gymnasium environment for cross-country soaring:
an ASK-21 point-mass glider flies a triangle task (start cylinder, two turnpoints,
finish cylinder) over a random thermal field with wind and turbulence. The hot loops
(dynamics, lift field, turbulence) are Numba-compiled.

```python
from soaring_rl.envs import SoaringEnv, CurriculumSoaringEnv

env = SoaringEnv(task_distance_km=15, thermal_density=0.5, wind_speed=0.5)  # reward_mode="energy"
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

- **Observation (13D):** `x, y, alt, vx, vy, vz, roll_rate, yaw_rate, heading, groundspeed,
  dist_to_wp, bearing_to_wp, thermal_lift`
- **Action (2D, [-1, 1]):** `bank_cmd` (scaled to ±60°) and `pitch_cmd`, a speed command:
  target airspeed = best-L/D speed + 10 m/s × `pitch_cmd` (positive is faster)
- **Termination.** The scored deadline is part of the task. At each step the floor takes
  precedence, followed by a valid finish, then deadline expiry. All three terminate the
  episode. Terminal `info["outcome"]` is `landed_out`, `finished` or `timeout`. An external
  wrapper can still truncate a flight early.
- **Task:** start cylinder 3000 m, turnpoints 500 m, finish 3000 m; start needs 300 m altitude
- **Info:** includes `distance_to_go` (continuous remaining task distance) and `task_distance`

## Reward

`reward_mode` selects the reward.

### `energy` (default)

Potential-based shaping (Ng, Harada & Russell 1999) on the glide-range surplus

    Φ = ((alt − min_altitude) × energy_ld − distance_to_go) / 1000      [km]
    r_t = 10 × (Φ_t − Φ_t−1) − 0.01
          + 10 per turnpoint, + finish_bonus (300) on finish, − crash_penalty (100) on crash

The objective is to complete the circuit first and, within that, to use thermals as much
as helps. So the finish bonus dominates, there is no reward for finishing fast
(`finish_time_bonus` defaults to 0), and time spent climbing in lift costs only the
0.01 per second time penalty. Because Φ counts height, a glider that climbs before
finishing also finishes with more potential. Loitering that ends in a time-out or a crash
forfeits the finish bonus, so it never pays more than completing.

`energy_ld` defaults to 20, deliberately below the polar's best L/D of 34. Closing
distance and gaining height both raise Φ, so a glider is paid for climbing in lift, a
little for gliding efficiently, and loses for circling in sink. Because the dense part is
a potential difference, it does not change which policies are optimal for the sparse
finish/crash objective.

Evaluation metrics, in priority order: completion rate (finished within `max_time`,
no crash); then loiter use, measured as seconds spent circling (bank over 15°) while
climbing over 0.3 m/s and as total metres climbed; then course progress and time aloft.
A challenger beats the baseline if its completion rate is higher, or equal with more
circling climb.

**Optional speed experiment.** With `race_clock=C`, each step charges `C × elapsed / deadline`
for the time used in that step, and a landout also pays for the unused time. With
`reserve_cost=K`, each second costs an additional `K × deficit²`, where `deficit` is
the fraction of `reserve_margin` missing above the landout floor, clipped to [0,1].
Both costs default to zero. For example, a 150 m margin above a 150 m landout floor
targets 300 m AGL. The separate inference-time glide controller uses this margin in its
arrival budget. [Experiment and replay commands](../experiments/README.md#speed-and-reserve-experiment)

### `legacy`

The original hand-tuned reward (`SoaringEnv._compute_reward`): waypoint-distance progress,
heading alignment, a time penalty, lift and banking bonuses, speed and altitude terms,
+50 per waypoint, +500 on finish and −100 on crash. It also applies a "loitering"
penalty whenever the glider is in lift but not closing on the waypoint, which is larger
than the lift bonus. In practice that makes circling in a thermal a net loss: a scripted
pilot that thermals and finishes 9 of 10 easy tasks scores far lower under this reward
than one that glides straight and crashes in 6 of 10. Policies trained on it learn to
glide and never climb. It is kept for comparison.

`soaring_rl/rl/rewards.py` (`SoaringReward`) is not used by the environment.

## Realistic sky and what the agent sees

The 13D vector above is the raw observation of the original pipeline. The current agents wrap the
env in `EgocentricObservationWrapper(env, wind=True, cloud_map=True)` (`soaring_rl/envs/wrappers.py`):
12 pilot-centred features (relative bearing as sin/cos, distances, height above the floor, vario,
sensed lift, airspeed, bank, turn rate, time left), the wind in the glider's frame (2) and a
7 x 7 cloud map (49), then a 4-frame stack in `experiments/run.py`.

Constructor options (a task sampler can set them per task):

- `lift_sensor`: `'exact'` lift at the glider, `'vario'` (2 s lag, 0.15 m/s noise) or `'off'`
- `wind_sensor`: `'exact'` mean wind, or `'estimate'` (error of 1 m/s per axis, 5 min correlation)
- `thermal_drift`: the thermal field and its clouds move with the mean wind at the glider's height
- `thermal_radius`: median thermal radius in metres (WeGlide default 450)

The cloud cues come from `soaring_rl/envs/clouds.py`: each thermal shows a cloud with probability
0.7, with a position error of 400 m (std per axis) and a noisy strength, and there are 30% extra clouds with no
thermal. The `BOSS` and `REAL_BUCKETS` task sets in `soaring_rl/envs/task_generator.py` turn all of
this on with Allen-model thermals (150 m median radius, 1.5 to 2.5 per km²). The equations are in
[theory.md](theory.md#4-what-the-pilot-knows).

## Curriculum levels

These fixed levels belong to the original pipeline; `experiments/run.py` trains on the task
distributions in `task_generator.py` instead (`--level curr`, `currwind`, `gen`). Defined in `soaring_rl/rl/curriculum.py` (and mirrored in `CurriculumSoaringEnv`):

| Level | Leg distance | Thermals/km² | Wind | Advance at success rate | Min episodes |
|-------|--------------|--------------|------|-------------------------|--------------|
| easy | 15 km | 0.5 | 0.5 m/s | 40% | 30 |
| medium | 30 km | 0.5 | 2.0 m/s | 45% | 60 |
| hard | 60 km | 0.35 | 5.0 m/s | 40% | 100 |
| expert | 100 km | 0.25 | 9.0 m/s | 30% | 150 |

Task distance is the triangle leg, so the full task is three times as long.

## Glider Dynamics Model

### ASK-21 Physical Parameters

```mermaid
graph TB
    subgraph Airframe["ASK-21 Airframe"]
        MASS["Mass: 500 kg"]
        WING["Wing Area: 17.95 m²"]
        SPAN["Wingspan: 17.0 m"]
        AR["Aspect Ratio: 17.0"]
    end

    subgraph Performance["Performance"]
        LD["Best L/D: 34"]
        SINK["Min Sink: 0.65 m/s"]
        VBEST["Best Glide: 24 m/s (85 km/h)"]
    end

    subgraph Limits["Limits"]
        VSTALL["V_stall: 18 m/s"]
        VNE["V_NE: 55 m/s"]
        BANK["Max Bank: ±60°"]
        PITCH["Max Pitch: ±15°"]
    end
```

### Polar Curve

The sink rate is computed from the polar equation:

```
CD = CD0 + K × CL²

Where:
  CD0 = 0.0108 (parasitic drag)
  K = 0.0185 (induced drag factor)

Sink = V / (CL/CD) × load_factor
```

```mermaid
xychart-beta
    title "ASK-21 Speed Polar"
    x-axis "Airspeed (m/s)" [18, 24, 30, 36, 42, 48, 54]
    y-axis "Sink Rate (m/s)" 0.5 --> 3.5
    line [1.2, 0.65, 0.8, 1.1, 1.5, 2.0, 2.7]
```

### Coordinated Turn Model

```mermaid
graph LR
    BANK[Bank Angle φ] --> LOAD["Load Factor<br/>n = 1/cos(φ)"]
    LOAD --> TURN["Turn Rate<br/>ω = g×tan(φ)/V"]
    LOAD --> SINK["Increased Sink<br/>sink × n"]
```

| Bank Angle | Load Factor | Turn Rate (at 25 m/s) | Sink Multiplier |
|------------|-------------|----------------------|-----------------|
| 0° | 1.00 | 0 °/s | 1.0× |
| 30° | 1.15 | 6.5 °/s | 1.15× |
| 45° | 1.41 | 11.3 °/s | 1.41× |
| 60° | 2.00 | 19.5 °/s | 2.0× |

## Thermal Model

### WeGlide Calibration

Based on analysis of ~1,500 detected thermals from 348 Florida flights:

```mermaid
graph TB
    subgraph Statistics["Thermal Statistics"]
        RADIUS["Radius<br/>μ=450m, σ=200m<br/>Range: 270-1250m"]
        STRENGTH["Strength<br/>μ=1.2 m/s, σ=0.5 m/s<br/>Range: 0.2-2.4 m/s"]
    end

    subgraph Distribution["Distribution"]
        LOGNORM["Lognormal Distribution"]
    end

    RADIUS --> LOGNORM
    STRENGTH --> LOGNORM
```

### Thermal Structure

```mermaid
graph TB
    subgraph Vertical["Vertical Profile (Lenschow-Stephens)"]
        TOP["Top (z*=1.0): 0% strength"]
        MID["Peak (z*=0.3-0.4): 100% strength"]
        BASE["Base (z*=0.1): 30% strength"]
        SURFACE["Surface: 0% strength"]
    end

    subgraph Radial["Radial Profile"]
        CORE["Core (r<0.3R): 100% strength"]
        RING["Ring (0.3R<r<R): Gaussian decay"]
        OUTSIDE["Outside (r>R): Compensating sink"]
    end
```

**Vertical Profile Equation:**

```python
def vertical_profile(z_star):
    if z_star < 0.4:
        return 0.6 + 1.0 * z_star  # Increasing with altitude
    else:
        return 1.0 * (1.0 - z_star) / 0.6  # Decreasing toward top
```

**Radial Profile:**

```python
def radial_profile(r, radius):
    if r < radius * 0.3:
        return 1.0  # Strong core
    elif r < radius:
        normalized_r = (r - radius * 0.3) / (radius * 0.7)
        return exp(-2.0 * normalized_r ** 2)  # Gaussian
    else:
        excess = (r - radius) / radius
        return -0.2 * (1.0 - excess)  # Compensating sink
```
