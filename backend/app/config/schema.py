"""Validated experiment configuration for the training service."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RewardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="Name of a reward term registered by the selected task.", min_length=1, max_length=100)
    enabled: bool = Field(default=True, description="Whether this reward term contributes to training.")
    weight: float = Field(description="Reward multiplier. Its sign and initial value come from the selected mjlab task.", ge=-1000.0, le=1000.0)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(description="Registered mjlab task ID, such as Mjlab-Velocity-Flat-Unitree-G1.", min_length=1, max_length=200)
    algorithm: Literal["ppo", "sac"] = Field(default="ppo", description="Training algorithm; PPO is available and SAC is reserved.")
    total_steps: int = Field(default=100_000, description="Requested environment transitions. Converted to PPO iterations using num_envs times steps_per_env; may round up.", ge=1_000, le=100_000_000)
    num_envs: int = Field(default=1024, description="Parallel MuJoCo environments. Values above 1024 produce a warning; hard cap is 2048.", ge=1, le=2048)
    num_runs: int = Field(default=1, description="Number of independent training runs.", ge=1, le=20)
    models_per_run: int = Field(default=1, description="Number of seeds/models trained for each run.", ge=1, le=20)
    visualization: Literal["off", "on"] = Field(default="off", description="Store whether visualization is requested; it is not wired to mjlab rendering in this step.")

    rewards: list[RewardConfig] = Field(default_factory=list, description="Enabled reward terms and their weights, based on the selected task registry configuration.")

    learning_rate: float | None = Field(default=None, description="PPO optimizer learning rate; unset keeps the selected task's configured value.", ge=1e-6, le=0.1)
    gamma: float | None = Field(default=None, description="PPO reward discount factor; unset keeps the selected task's configured value.", ge=0.0, le=1.0)
    clip_range: float | None = Field(default=None, description="PPO policy clipping parameter (mjlab calls this clip_param); unset keeps the selected task's value.", ge=0.01, le=0.5)
    entropy_coef: float | None = Field(default=None, description="PPO entropy loss coefficient; unset keeps the selected task's configured value.", ge=0.0, le=1.0)
    epochs: int | None = Field(default=None, description="PPO learning epochs per update; unset keeps the selected task's configured value.", ge=1, le=20)
    minibatches: int | None = Field(default=None, description="PPO mini-batches per update; unset keeps the selected task's configured value.", ge=1, le=64)
    steps_per_env: int | None = Field(default=None, description="Rollout steps per environment per update; unset keeps the selected task's configured value.", ge=1, le=4096)
    network_layers: list[Annotated[int, Field(ge=8, le=2048)]] | None = Field(default=None, description="Optional actor and critic hidden layer widths. Unset keeps the selected mjlab task's actual network sizes.", min_length=1, max_length=6)
    episode_length_s: float | None = Field(default=None, description="Optional episode duration in seconds; leave unset to keep the selected task's default.", ge=0.1, le=3600.0)
    action_scale: float | None = Field(default=None, description="Optional scalar action scale for tasks with one scalar joint-position scale; leave unset to keep the task default.", ge=0.001, le=10.0)

    @model_validator(mode="after")
    def valid_combinations(self) -> "ExperimentConfig":
        if self.algorithm == "sac":
            raise ValueError("SAC is reserved; only algorithm='ppo' can be launched.")
        if self.steps_per_env is not None and self.minibatches is not None and self.num_envs * self.steps_per_env < self.minibatches:
            raise ValueError("num_envs times steps_per_env must be at least minibatches.")
        names = [reward.name for reward in self.rewards]
        if len(names) != len(set(names)):
            raise ValueError("Reward term names must be unique.")
        return self

