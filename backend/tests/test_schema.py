import pytest
from pydantic import ValidationError

from app.config.schema import ExperimentConfig


def base():
    return {"task_id": "Example", "total_steps": 2000}


def test_limits():
    with pytest.raises(ValidationError):
        ExperimentConfig(**(base() | {"num_envs": 2049}))
    with pytest.raises(ValidationError):
        ExperimentConfig(**(base() | {"learning_rate": 1.0}))


def test_invalid_combinations():
    with pytest.raises(ValidationError, match="reserved"):
        ExperimentConfig(**(base() | {"algorithm": "sac"}))
    with pytest.raises(ValidationError, match="unique"):
        ExperimentConfig(**(base() | {"rewards": [{"name": "x", "weight": 1}, {"name": "x", "weight": 2}]}))
