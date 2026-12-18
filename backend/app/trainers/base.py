from abc import ABC, abstractmethod
from typing import Any

from app.config.schema import ExperimentConfig


class Trainer(ABC):
    @abstractmethod
    def build_command(self, cfg: ExperimentConfig, seed: int, log_dir: str) -> list[str]:
        """Return a subprocess argument vector; never invoke a shell."""

    @abstractmethod
    def parse_metrics(self, line: str) -> dict[str, Any] | None:
        """Return normalized metrics from one stdout line, or None."""
