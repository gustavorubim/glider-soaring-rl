"""Named reward settings. New training must pick one, so a default can never slip in unnoticed."""

REWARDS = {
    # The first energy reward. It pays for plain gliding and ignores wind. Kept to reproduce old studies.
    "glide20": dict(energy_ld=20.0, phi_cap=None, energy_wind=False),
    # What the autonomous pilot trained on: real glide ratio, wind-aware, no credit for spare height.
    "surplus34": dict(energy_ld=34.0, phi_cap=0.0, energy_wind=True),
}


def set_reward(env, name):
    """Apply a named reward to a SoaringEnv (or a wrapper around one) and record the choice."""
    base = env.unwrapped
    for k, v in REWARDS[name].items():
        setattr(base, k, v)
    base.reward_name = name
    return env


def require_reward(env):
    """Raise unless the reward was chosen by name."""
    name = getattr(env.unwrapped, "reward_name", None)
    if name not in REWARDS:
        raise ValueError("Choose a reward with set_reward before training on this environment")
    for k, v in REWARDS[name].items():
        if getattr(env.unwrapped, k) != v:
            raise ValueError(f"{k} no longer matches the {name} reward")
    return name
