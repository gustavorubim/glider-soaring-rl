# Phase 3: Training Refinement and Validation

## Completed in Phase 2 (Issues #1-5)
- [x] BC initialization default (train_rl.py)
- [x] Thermal reward weight increased to 0.4
- [x] Easy curriculum thermal density reduced to 0.5
- [x] Observation normalization default (train_rl.py)
- [x] Thermal_lift added to observation space (13D)

---

## Medium-Term Improvements

### 1. Heading Alignment Bonus
**File**: `soaring_rl/envs/soaring_env.py`
- Current heading alignment coefficient: ~0.08 (if present)
- Increase to 0.15 to encourage straighter flying toward waypoints
- Helps agent learn navigation vs pure thermaling

### 2. Intermediate Curriculum Level (45km)
**File**: `soaring_rl/rl/curriculum.py`
- Add level between Medium (30km) and Hard (60km)
- Suggested parameters:
  ```python
  CurriculumLevel(
      name="intermediate",
      task_distance_km=45.0,
      thermal_density=0.4,
      wind_speed=3.5,
      success_threshold=0.42,
      min_episodes=80,
  )
  ```
- Provides smoother difficulty progression

### 3. Entropy Coefficient Tuning
**File**: `soaring_rl/rl/ppo_trainer.py` or CLI args
- Current: `ent_coef=0.005`
- Consider increasing to `0.01` for more exploration
- Especially helpful early in training when agent may get stuck

### 4. Validate BC-PPO Integration
**Task**: Training validation run
```bash
uv run python scripts/train_rl.py \
  --bc-checkpoint checkpoints/bc/best_model.pt \
  --normalizer checkpoints/bc/normalizer.npz \
  --timesteps 500000 \
  --verbose 2
```
- Verify BC weights properly initialize PPO policy
- Monitor TensorBoard for improved starting performance
- Should see positive rewards early (vs random init)

---

## Longer-Term Enhancements

### 5. Temporal Thermal Dynamics
**Files**: `soaring_rl/envs/thermal_model.py`
- Currently thermals are static (fixed positions)
- Add thermal lifecycle: birth, growth, decay, death
- Add thermal drift with wind
- More realistic training scenarios

### 6. Horizontal Wind Field Variation
**Files**: `soaring_rl/envs/wind_model.py`
- Currently homogeneous wind field
- Add spatial variation (convergence zones, ridge lift)
- Different wind at different altitudes (backing/veering)

### 7. Full Pitch Dynamics
**Files**: `soaring_rl/envs/glider_dynamics.py`
- Currently pitch_cmd controls speed directly
- Add proper pitch angle tracking
- Model energy management (dive for speed, pull up to climb)

### 8. Enhanced Reward Shaping
**Files**: `soaring_rl/envs/soaring_env.py`
- Add McCready speed-to-fly bonus
- Penalize unnecessary maneuvering (energy waste)
- Bonus for completing waypoint at higher altitude

---

## Evaluation and Benchmarking

### 9. Systematic Evaluation Suite
Create `scripts/evaluate.py`:
- Test trained agent across all curriculum levels
- Report success rate, flight time, thermal exploitation %
- Generate comparison plots vs BC policy

### 10. Real Flight Comparison
- Compare RL agent trajectories to WeGlide expert flights
- Thermal centering accuracy
- Task completion efficiency

---

## Training Milestones

| Phase | Target | Metric |
|-------|--------|--------|
| Phase 3a | Easy level mastery | >60% success rate |
| Phase 3b | Medium level | >50% success rate |
| Phase 3c | Hard level | >40% success rate |
| Phase 3d | Expert level | >30% success rate |

## Quick Reference Commands

```bash
# Full training run with all Phase 2 improvements
uv run python scripts/train_rl.py \
  --bc-checkpoint checkpoints/bc/best_model.pt \
  --normalizer checkpoints/bc/normalizer.npz \
  --timesteps 5000000 \
  --n-envs 16

# Monitor training
uv run tensorboard --logdir tensorboard_logs/ppo

# Generate evaluation video
uv run python scripts/diagnostics.py --video-only --video-steps 3000

# Run tests
uv run pytest
```
