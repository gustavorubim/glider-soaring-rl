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

- The raw 13D observation contains `x, y, alt, vx, vy, vz, roll_rate, yaw_rate, heading,
  groundspeed, dist_to_wp, bearing_to_wp, thermal_lift`. The egocentric policy reads horizontal
  air-relative speed, calculated from the ground velocity and the horizontal wind applied
  during the dynamics step. The two speed channels serve different observation layouts.
- The action contains `bank_cmd` and `pitch_cmd` in [−1, 1]. The commanded bank spans ±60°.
  The second channel commands the nominal best-glide speed plus 10 m/s times the action.
  The dynamics limit the speed target and the bank the available lift can support.
- An episode terminates when the glider drops below `min_altitude` (default 150 m), completes the
  course, or reaches its task deadline (default 7,200 s). The physical floor takes precedence
  over a simultaneous finish. A valid finish at the deadline counts. Each terminal transition
  sets `terminated=True`, `truncated=False` and records `info["outcome"]` as `landed_out`,
  `finished` or `timeout`.
- The standard course uses a 3,000 m start cylinder, 500 m turnpoints and a 3,000 m finish
  cylinder. The start requires 300 m altitude. The task sampler can vary the geometry and deadline.
- `info["distance_to_go"]` is the continuous remaining course distance. `info["task_distance"]`
  gives the whole course length.

## Reward

`reward_mode` selects the reward.

### `energy` (default)

Potential-based shaping (Ng, Harada & Russell 1999) on the glide-range surplus

    Φ = ((alt − min_altitude) × energy_ld − distance_to_go) / 1000      [km]
    r_t = 10 × (Φ_t − Φ_t−1) − 0.01
          + 10 per turnpoint, + finish_bonus (300) on finish, − crash_penalty (100) on crash

The constructor defaults to `energy_ld=20`. The published capped policy uses 34, wind-adjusted
remaining distance and a potential capped at zero. The default finish-time bonus is zero.
The original potential difference pays for height accumulated by the end of an episode.
With a discounted learner it can reward staying high near the goal. The exact shaping option
(`--pbrs`) instead uses `10 × (γΦ′ − Φ)` and zero terminal potential. With the learner's
discount, its discounted shaping return depends only on the initial state.

The overnight experiments score the physical flight independently of its training reward.
They count completed tasks and landouts, track true time below 300 m, and compare elapsed
and circling time on courses both pilots finish. A failed flight uses its entire deadline
in the all-start time comparison. Some training arms use a separate terminal mission
payoff. [Objectives, panels and decision criteria](overnight-generalization.md)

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
    title "Reference simulation, wings-level sink"
    x-axis "Airspeed (m/s)" [18, 24, 30, 36, 42, 48, 54]
    y-axis "Sink Rate (m/s)" 0.5 --> 4.0
    line [0.60, 0.68, 0.93, 1.36, 1.99, 2.85, 3.96]
```

### Coordinated Turn Model

Available lift limits the achieved bank in the coordinated-glide approximation. At airspeed
`V` the maximum load factor is `½ρV²S CL_MAX / (mg)`. The achieved bank sets both curvature
(`g tan(φ) / V`) and the lift coefficient used to compute drag. At 20 m/s in the reference
model, a 60° command reaches at most 42.0° bank and 25.3°/s turn rate. There is no
post-stall attitude model.

| Achieved bank at 25 m/s | Load factor | Turn rate | Still-air sink |
|---|---:|---:|---:|
| 0° | 1.00 | 0.0°/s | 0.708 m/s |
| 30° | 1.15 | 13.0°/s | 0.818 m/s |
| 45° | 1.41 | 22.5°/s | 1.039 m/s |
| 60° | 2.00 | 38.9°/s | 1.699 m/s |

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
