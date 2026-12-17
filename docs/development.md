# Development

```bash
uv sync --dev            # install with dev tools
uv run pytest            # run the test suite
uv run ruff check .      # lint
```

You need Python 3.12 or newer. On Windows and Linux, `uv sync` installs torch from the CUDA 13.2 index
set in `pyproject.toml`, even without an NVIDIA GPU. For a CPU-only setup:

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install --no-sources -e . pytest pytest-cov ruff
```

If the repository is in a OneDrive folder and `uv` fails with a hardlink error, set `UV_LINK_MODE=copy` first.

## Testing Strategy

The test suite verifies critical invariants:

```mermaid
graph TB
    subgraph Preprocessing["test_preprocessing.py"]
        P1["State is 12D (IL data)"]
        P2[No action leakage]
        P3[Normalizer save/load]
        P4[Transform consistency]
    end

    subgraph Environment["test_env.py"]
        E1["Obs space = 13D Box"]
        E2["Action space = 2D [-1,1]"]
        E3["reset() returns correct types"]
        E4["step() returns 5 values"]
        E5[Deterministic with seed]
    end

    subgraph Normalization["test_normalization.py"]
        N1[Wrapper changes obs]
        N2[IL-RL consistency]
        N3[Save/load preserves values]
    end

    subgraph Reward["test_energy_reward.py"]
        R1[Climbing in lift is rewarded]
        R2[Circling in sink is penalized]
        R3[Legacy reward still runs]
    end
```

### Key Test Cases

```python
# Verify no action leakage
def test_no_action_leakage(sample_flight):
    state = sample_flight.get_state_array()
    for i in range(10):
        assert not np.allclose(state[:, i], sample_flight.bank)
        assert not np.allclose(state[:, i], sample_flight.pitch)

# Verify IL-RL normalization consistency
def test_wrapper_uses_normalizer_correctly():
    raw_obs = env.reset()
    wrapped_obs = wrapped_env.reset()
    expected = normalizer.transform(raw_obs)
    np.testing.assert_allclose(wrapped_obs, expected)
```

## Performance Considerations

### Vectorized Environments

```mermaid
graph LR
    subgraph Serial["Serial (Slow)"]
        S1[Env] --> S2[Step] --> S3[Wait] --> S4[Next]
    end

    subgraph Parallel["Parallel (Fast)"]
        P1[Env 1] --> STEP[Step All]
        P2[Env 2] --> STEP
        P3[Env 3] --> STEP
        P4[Env N] --> STEP
        STEP --> COLLECT[Collect Results]
    end
```

| n_envs | Throughput | Memory |
|--------|------------|--------|
| 1 | ~500 steps/s | Low |
| 4 | ~1800 steps/s | Medium |
| 8 | ~3200 steps/s | Higher |
| 16 | ~5000 steps/s | High |

### GPU Acceleration

```python
# Automatic device selection
device = "cuda" if torch.cuda.is_available() else "cpu"

# IL Training: ~5 min (GPU) vs ~28 min (CPU)
# PPO Training: ~10× faster on GPU
```


## Future Directions

### Potential Improvements

1. **Multi-Agent Training** - Multiple gliders coordinating
2. **Real Weather Integration** - NOAA forecast data
3. **Transfer Learning** - Train on simulation, deploy on real data
4. **Hierarchical RL** - High-level route planning + low-level control
5. **Transformer Architecture** - Replace LSTM with attention

### Research Questions

- Can RL discover novel thermalling strategies?
- How does curriculum shape final policy behavior?
- What's the minimum IL data needed for effective fine-tuning?

---
