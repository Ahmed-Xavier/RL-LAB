import os
import re
from pathlib import Path
from typing import Any

from app.config.schema import ExperimentConfig
from app.trainers.base import Trainer


class PpoRslTrainer(Trainer):
    def build_command(self, cfg: ExperimentConfig, seed: int, log_dir: str) -> list[str]:
        # Invoke a small adapter using mjlab's own TrainConfig and launch_training APIs.
        # This is needed because task reward terms aren't generic tyro CLI options.
        executable = os.environ.get("MJLAB_PYTHON")
        repo_root = Path(__file__).resolve().parents[3]
        local_venv_python = repo_root / "mjlab" / ".venv" / "Scripts" / "python.exe"
        if executable:
            python = executable
        elif local_venv_python.exists():
            python = str(local_venv_python)
        else:
            raise RuntimeError("mjlab Python was not found; set MJLAB_PYTHON to the interpreter in mjlab's environment")
        return [
            python, str(repo_root / "backend" / "app" / "trainers" / "mjlab_entrypoint.py"),
            "--task", cfg.task_id, "--config", str(Path(log_dir, "config.json").resolve()),
            "--seed", str(seed), "--log-root", str(Path(log_dir, "checkpoints").resolve()),
        ]

    def parse_metrics(self, line: str) -> dict[str, Any] | None:
        # Normalize structured JSON emitted by wrappers/fakes when present.
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and any(k in obj for k in ("step", "mean_reward", "loss")):
                return obj
        except (json.JSONDecodeError, TypeError):
            pass
        # RSL-RL text logs vary by logger/version. Parse common scalar forms conservatively.
        step_match = re.search(r"(?:Iteration|iter|step)\s*[:#]?\s*(\d+)", line, re.I)
        reward_match = re.search(r"(?:mean_reward|Mean reward|rew_mean)\s*[:=]\s*(-?[\d.eE+]+)", line, re.I)
        loss_match = re.search(r"(?:loss|surrogate_loss)\s*[:=]\s*(-?[\d.eE+]+)", line, re.I)
        episode_match = re.search(r"(?:episode_length|ep_len_mean)\s*[:=]\s*(-?[\d.eE+]+)", line, re.I)
        if not any((step_match, reward_match, loss_match, episode_match)):
            return None
        out: dict[str, Any] = {}
        for key, match in (("step", step_match), ("mean_reward", reward_match), ("loss", loss_match), ("episode_length", episode_match)):
            if match:
                out[key] = int(match.group(1)) if key == "step" else float(match.group(1))
        return out
