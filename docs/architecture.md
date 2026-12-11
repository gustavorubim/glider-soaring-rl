# Architecture

How the IL and RL pieces fit together: state and action spaces, networks, normalization,
weight transfer and curriculum. The simulator itself is described in
[environment.md](environment.md).

## System Architecture

The system follows a two-stage learning pipeline: Imitation Learning (IL) from expert pilots, followed by Reinforcement Learning (RL) fine-tuning.

```mermaid
flowchart TB
    subgraph Data["Data Pipeline"]
        WG[WeGlide API] --> FL[Flight Data]
        FL --> TD[Thermal Detection]
        TD --> DB[(SQLite DB)]
    end

    subgraph IL["Imitation Learning"]
        DB --> FE[Feature Engineering]
        FE --> DS[PyTorch Dataset]
        DS --> BC[Behavioral Cloning]
        BC --> ILM[IL Model Checkpoint]
    end

    subgraph RL["Reinforcement Learning"]
        ILM --> PPO[RecurrentPPO]
        ENV[SoaringEnv] --> PPO
        NORM[Normalizer] --> PPO
        CUR[Curriculum] --> PPO
        PPO --> RLM[RL Model Checkpoint]
    end

    subgraph Eval["Evaluation"]
        RLM --> VID[Video Renderer]
        RLM --> DIAG[Diagnostics]
        RLM --> TB[TensorBoard]
    end
```

## State Space Design

### The observation (12D for IL, 13D for RL)

The state space was carefully designed to:
1. **Match between IL and RL** - Identical features in both pipelines
2. **Prevent action leakage** - Bank/pitch are NOT included in state
3. **Provide sufficient information** - All needed for flight decisions

```mermaid
graph LR
    subgraph Position["Position (3D)"]
        X[x: East position]
        Y[y: North position]
        ALT[alt: Altitude]
    end

    subgraph Velocity["Velocity (3D)"]
        VX[vx: East velocity]
        VY[vy: North velocity]
        VZ[vz: Vertical velocity]
    end

    subgraph Rates["Angular Rates (2D)"]
        RR[roll_rate: Bank change rate]
        YR[yaw_rate: Turn rate]
    end

    subgraph Navigation["Navigation (2D)"]
        HDG[heading: Direction]
        GS[groundspeed: Horizontal speed]
    end
```

**State Array Structure (IL 12D; RL adds thermal_lift as 13th feature):**

| Index | Feature | Units | Description |
|-------|---------|-------|-------------|
| 0 | x | meters | East position (local frame) |
| 1 | y | meters | North position (local frame) |
| 2 | alt | meters | Altitude above ground |
| 3 | vx | m/s | Velocity east component |
| 4 | vy | m/s | Velocity north component |
| 5 | vz | m/s | Vertical velocity (climb rate) |
| 6 | roll_rate | rad/s | Rate of bank angle change |
| 7 | yaw_rate | rad/s | Turn rate |
| 8 | heading | radians | Direction (0=North, π/2=East) |
| 9 | groundspeed | m/s | Horizontal speed |
| 10 | dist_to_wp | m | Distance to waypoint (IL uses lookahead waypoint) |
| 11 | bearing_to_wp | radians | Bearing to waypoint (0=North, π/2=East) |
| 12 | thermal_lift | m/s | Estimated lift (RL observation only) |

### Preventing Action Leakage

A critical design decision: **bank and pitch angles are NOT included in the state**.

```mermaid
graph TD
    subgraph Problem["The Leakage Problem"]
        BS[Bank in State] --> PRED[Model predicts bank]
        PRED --> ID[Identity function!]
        ID --> NOGEN[No generalization]
    end

    subgraph Solution["Our Solution"]
        KINEMATIC[turn_rate, climb_rate] --> DERIVE[Derive bank/pitch]
        DERIVE --> ACTION[Action labels]
        STATE["12D (IL) / 13D (RL) State"] --> MODEL
        MODEL --> PREDICT[Predict actions]
        ACTION --> LOSS[Compute loss]
        PREDICT --> LOSS
    end
```

Bank and pitch are **computed** from kinematics for action labels but **excluded** from the observation:

```python
# Action derivation (for labels, not features)
bank = np.arctan2(groundspeed * turn_rate_rad, G)
action_bank = bank / np.radians(60.0)  # Normalize to [-1, 1]

# State array (IL 12D) - NO bank, NO pitch
state_il = [x, y, alt, vx, vy, vz, roll_rate, yaw_rate, heading, groundspeed, dist_to_wp, bearing_to_wp]
# RL observation adds thermal_lift as 13th feature
state_rl = state_il + [thermal_lift]
```

## Action Space

The action space is 2-dimensional continuous:

```mermaid
graph LR
    subgraph Actions["2D Action Space"]
        BANK["bank_cmd ∈ [-1, 1]"]
        PITCH["pitch_cmd ∈ [-1, 1]"]
    end

    BANK --> BANKSCALE["→ ±60° bank angle"]
    PITCH --> PITCHSCALE["→ Speed control (±10 m/s from best glide)"]
```

| Action | Range | Physical Mapping | Effect |
|--------|-------|------------------|--------|
| bank_cmd | [-1, 1] | ±60° bank angle | Controls turn rate |
| pitch_cmd | [-1, 1] | Speed adjustment | -1 = faster, +1 = slower |

## Neural Network Architecture

### LSTM Policy Network

```mermaid
graph TB
    subgraph Input["Input Layer"]
        OBS["Observation [B, T, 12] (IL) / [B, T, 13] (RL)"]
    end

    subgraph Encoder["Encoder Block"]
        FC1["Linear(12 or 13 → 128)"]
        LN["LayerNorm(128)"]
        RELU1["ReLU"]
        DROP1["Dropout(0.1)"]
    end

    subgraph RNN["LSTM Stack"]
        LSTM["LSTM(128 → 256, 2 layers)"]
        HIDDEN["Hidden State [h, c]"]
    end

    subgraph Decoder["Decoder Block"]
        FC2["Linear(256 → 128)"]
        RELU2["ReLU"]
        DROP2["Dropout(0.1)"]
        FC3["Linear(128 → 2)"]
        TANH["Tanh (normalize to [-1,1])"]
    end

    OBS --> FC1 --> LN --> RELU1 --> DROP1
    DROP1 --> LSTM
    HIDDEN --> LSTM
    LSTM --> FC2 --> RELU2 --> DROP2 --> FC3 --> TANH
    TANH --> ACT["Action [B, T, 2]"]
```

**Key Design Choices:**

1. **LayerNorm after encoder** - Stabilizes training, especially for BC
2. **2-layer LSTM** - Captures temporal dependencies (~5 min sequences)
3. **Shared LSTM for actor** - RecurrentPPO uses shared features
4. **Tanh output** - Natural [-1, 1] action bounds

### Weight Initialization

```python
# LSTM: Orthogonal (prevents gradient explosion/vanishing)
nn.init.orthogonal_(lstm_weights)

# Linear: Xavier uniform (balanced gradients)
nn.init.xavier_uniform_(linear_weights)

# Biases: Zero initialization
nn.init.zeros_(biases)
```

## Normalization Pipeline

Ensuring IL and RL see identically normalized observations is critical.

```mermaid
sequenceDiagram
    participant IL as IL Training
    participant NORM as StateNormalizer
    participant FILE as normalizer.npz
    participant RL as RL Training
    participant WRAP as NormalizedObservationWrapper

    IL->>NORM: fit(training_states)
    NORM->>NORM: Compute mean, std
    NORM->>FILE: save(path)

    RL->>FILE: load_normalizer(path)
    FILE->>WRAP: Create wrapper
    WRAP->>RL: Wrapped environment

    Note over RL,WRAP: Every observation is<br/>normalized identically to IL
```

**StateNormalizer Implementation:**

```python
class StateNormalizer:
    def fit(self, states):
        self.mean = np.mean(states, axis=0)  # [12]
        self.std = np.std(states, axis=0)    # [12]
        self.std[self.std < 1e-6] = 1.0      # Prevent /0

    def transform(self, states):
        return (states - self.mean) / self.std
```

**NormalizedObservationWrapper:**

```python
class NormalizedObservationWrapper(gym.ObservationWrapper):
    def observation(self, obs):
        # Apply same normalization as IL training
        return self.normalizer.transform(obs)
```

## Imitation Learning Pipeline

### Data Flow

```mermaid
flowchart LR
    subgraph Source["Data Source"]
        DB[(SQLite)]
    end

    subgraph Load["Loading"]
        LOADER[FlightDataLoader]
    end

    subgraph Process["Processing"]
        FE[FeatureEngineering]
        PF[ProcessedFlight]
    end

    subgraph Dataset["PyTorch Dataset"]
        SW[SlidingWindowDataset]
        SEQ["Sequences [64, 12]"]
        ACT["Actions [64, 2]"]
    end

    subgraph Training["Training Loop"]
        MODEL[LSTMPolicy]
        LOSS[MSE Loss]
        OPT[AdamW]
    end

    DB --> LOADER --> FE --> PF --> SW
    SW --> SEQ --> MODEL
    MODEL --> PRED[Predictions]
    PRED --> LOSS
    ACT --> LOSS
    LOSS --> OPT --> MODEL
```

### Sliding Window Dataset

```mermaid
graph TB
    subgraph Flight["Flight Data (N timesteps)"]
        T1[t=0] --- T2[t=1] --- T3[t=2] --- T4[...] --- TN[t=N]
    end

    subgraph Windows["Sliding Windows"]
        W1["Window 1: [0:64]"]
        W2["Window 2: [16:80]"]
        W3["Window 3: [32:96]"]
        WN["Window K: [N-64:N]"]
    end

    Flight --> |"seq_len=64<br/>stride=16"| Windows
```

**Parameters:**
- `seq_len = 64` (~5 minutes at 5s sampling)
- `stride = 16` (75% overlap for data augmentation)
- `batch_size = 64`

### Training Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Optimizer | AdamW | Better weight decay handling |
| Learning Rate | 1e-4 | Standard for LSTM training |
| Weight Decay | 1e-5 | Mild regularization |
| Gradient Clip | 1.0 | Prevent LSTM explosion |
| Early Stopping | 10 epochs | Prevent overfitting |
| Train/Val/Test | 70/15/15 | Standard split |

## Reinforcement Learning Pipeline

### RecurrentPPO Architecture

```mermaid
graph TB
    subgraph Env["Vectorized Environments"]
        E1[Env 1]
        E2[Env 2]
        E3[Env 3]
        EN[Env N]
    end

    subgraph Policy["RecurrentActorCriticPolicy"]
        FE[EncoderExtractor]
        LSTM[Shared LSTM]
        ACTOR[Actor Head]
        CRITIC[Critic Head]
    end

    subgraph Rollout["Rollout Buffer"]
        OBS[Observations]
        ACT[Actions]
        REW[Rewards]
        DONE[Dones]
        HIDDEN[LSTM States]
    end

    E1 --> OBS
    E2 --> OBS
    E3 --> OBS
    EN --> OBS

    OBS --> FE --> LSTM
    LSTM --> ACTOR --> ACT
    LSTM --> CRITIC --> VALUE[Values]

    ACT --> Env

    OBS --> Rollout
    ACT --> Rollout
    REW --> Rollout
    HIDDEN --> Rollout
```

### BC → PPO Weight Transfer

```mermaid
sequenceDiagram
    participant BC as BC Model
    participant PPO as PPO Policy
    participant ENC as Encoder Weights
    participant LSTM as LSTM Weights

    BC->>BC: Load checkpoint
    BC->>ENC: Extract encoder.0.weight/bias
    BC->>ENC: Extract encoder.1.weight/bias (LayerNorm)
    BC->>LSTM: Extract lstm.weight_ih_l0/l1
    BC->>LSTM: Extract lstm.weight_hh_l0/l1
    BC->>LSTM: Extract lstm.bias_ih_l0/l1
    BC->>LSTM: Extract lstm.bias_hh_l0/l1

    ENC->>PPO: Map to features_extractor.encoder.*
    LSTM->>PPO: Map to lstm_actor.*

    Note over PPO: Actor head randomly initialized<br/>Critic head randomly initialized
```

### PPO Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| n_steps | 8192 | Rollout length per env |
| batch_size | 256 | Minibatch size |
| n_epochs | 5 | Updates per rollout |
| gamma | 0.995 | High discount (long horizon) |
| clip_range | 0.1 | Conservative updates for fine-tuning |
| ent_coef | 0.005 | Mild exploration |
| learning_rate | 3e-5 | Low for BC initialization |
| max_grad_norm | 0.5 | Gradient clipping |

### LSTM State Management

RecurrentPPO handles LSTM states across episode boundaries:

```mermaid
stateDiagram-v2
    [*] --> Running: reset()
    Running --> Running: step() [not done]
    Running --> EpisodeEnd: step() [done=True]
    EpisodeEnd --> Running: episode_start=True

    note right of Running
        LSTM state carried forward
    end note

    note right of EpisodeEnd
        LSTM state reset
        (h, c) = zeros
    end note
```

```python
# During prediction
action, state = model.predict(
    obs,
    state=lstm_state,           # Previous (h, c)
    episode_start=episode_start, # [True] on new episode
    deterministic=True,
)
```

## Curriculum Learning

### Level Progression

```mermaid
graph LR
    EASY["Easy<br/>15km legs, 0.5/km², 0.5m/s"]
    MEDIUM["Medium<br/>30km legs, 0.5/km², 2m/s"]
    HARD["Hard<br/>60km legs, 0.35/km², 5m/s"]
    EXPERT["Expert<br/>100km legs, 0.25/km², 9m/s"]

    EASY -->|"≥40% success<br/>30+ episodes"| MEDIUM
    MEDIUM -->|"≥45% success<br/>60+ episodes"| HARD
    HARD -->|"≥40% success<br/>100+ episodes"| EXPERT
```

### CurriculumCallback Integration

```mermaid
sequenceDiagram
    participant PPO as PPOTrainer
    participant CB as CurriculumCallback
    participant CM as CurriculumManager
    participant ENV as VecEnv

    loop Every Step
        PPO->>CB: on_step(rewards, dones, infos)

        alt Episode Done
            CB->>CM: record_episode(success, reward)
            CM->>CM: Update history

            alt Every 20 Episodes
                CB->>CM: should_advance()?

                alt Success Rate ≥ Threshold
                    CM->>CM: advance_level()
                    CM-->>CB: Log level change
                end
            end
        end
    end
```
