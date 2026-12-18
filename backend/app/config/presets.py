"""Small presets that only override rollout size and parallelism."""
PRESETS = {
    "quick_test": {"total_steps": 2_000, "num_envs": 64},
    "normal": {"total_steps": 100_000, "num_envs": 512},
    "long": {"total_steps": 1_000_000, "num_envs": 1024},
}


def get_presets() -> dict[str, dict[str, int]]:
    return {name: dict(values) for name, values in PRESETS.items()}
