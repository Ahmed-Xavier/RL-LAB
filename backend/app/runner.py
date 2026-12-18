"""Single-slot subprocess queue for training jobs."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config.schema import ExperimentConfig
from app.db import Database
from app.trainers.base import Trainer


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobRunner:
    def __init__(self, db: Database, trainer: Trainer, runs_root: str = "runs", max_concurrent: int = 1):
        if max_concurrent != 1:
            raise ValueError("This build supports max_concurrent=1 to protect limited VRAM.")
        self.db, self.trainer = db, trainer
        self.runs_root = Path(runs_root)
        self.max_concurrent = max_concurrent
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.worker_task: asyncio.Task | None = None

    async def start(self):
        if self.worker_task is None or self.worker_task.done():
            self.worker_task = asyncio.create_task(self._worker())

    async def submit(self, cfg: ExperimentConfig) -> str:
        experiment_id = uuid.uuid4().hex
        items = []
        for index in range(cfg.num_runs):
            for model_index in range(cfg.models_per_run):
                seed = 42 + index * cfg.models_per_run + model_index
                folder = self.runs_root / experiment_id / str(index + 1) / str(seed)
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "checkpoints").mkdir(exist_ok=True)
                (folder / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
                items.append({"run_index": index + 1, "seed": seed, "directory": str(folder)})
        self.db.create_experiment(experiment_id, cfg.model_dump(mode="json"), items)
        self.jobs[experiment_id] = {"config": cfg, "cancel": False, "process": None}
        await self.queue.put(experiment_id)
        return experiment_id

    async def stop(self, experiment_id: str) -> bool:
        job = self.jobs.get(experiment_id)
        existing = self.db.get_experiment(experiment_id)
        if existing is None or existing["status"] in {"finished", "failed", "stopped"}:
            return False
        if job is None:
            return False
        job["cancel"] = True
        process = job.get("process")
        if process and process.returncode is None:
            await self._terminate_tree(process)
        return True

    async def _terminate_tree(self, process: asyncio.subprocess.Process):
        if os.name == "nt":
            # CREATE_NEW_PROCESS_GROUP is used on spawn; taskkill terminates descendants too.
            killer = await asyncio.create_subprocess_exec("taskkill", "/PID", str(process.pid), "/T", "/F", stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            await killer.wait()
        else:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                await asyncio.wait_for(process.wait(), timeout=5)
            except (ProcessLookupError, asyncio.TimeoutError):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if process.returncode is None:
            await process.wait()

    async def _worker(self):
        while True:
            experiment_id = await self.queue.get()
            job = self.jobs.get(experiment_id)
            if job is None:
                self.queue.task_done()
                continue
            exp = self.db.get_experiment(experiment_id)
            self.db.set_experiment_status(experiment_id, "running")
            failed = False
            for row in exp["runs"]:
                if job["cancel"]:
                    self.db.set_run(row["id"], "stopped", finished_at=utcnow())
                    continue
                folder = Path(row["directory"])
                self.db.set_run(row["id"], "running", started_at=utcnow())
                stdout_path = folder / "stdout.log"
                metrics_path = folder / "metrics.jsonl"
                kwargs: dict[str, Any] = {"cwd": folder, "stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.STDOUT}
                if os.name == "nt":
                    kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                else:
                    kwargs["start_new_session"] = True
                errors: deque[str] = deque(maxlen=30)
                with stdout_path.open("w", encoding="utf-8", errors="replace") as log, metrics_path.open("w", encoding="utf-8") as metrics:
                    try:
                        command = self.trainer.build_command(job["config"], row["seed"], str(folder))
                        proc = await asyncio.create_subprocess_exec(*command, **kwargs)
                    except Exception as exc:
                        failed = True
                        errors.append(str(exc))
                        self.db.set_run(row["id"], "failed", exit_code=-1, error_lines=list(errors), finished_at=utcnow())
                        continue
                    job["process"] = proc
                    while True:
                        raw = await proc.stdout.readline()
                        if not raw:
                            break
                        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                        log.write(line + "\n"); log.flush()
                        if line.strip():
                            errors.append(line)
                        parsed = self.trainer.parse_metrics(line)
                        if parsed is not None:
                            metrics.write(json.dumps(parsed, allow_nan=False) + "\n"); metrics.flush()
                    code = await proc.wait()
                    job["process"] = None
                if job["cancel"]:
                    self.db.set_run(row["id"], "stopped", exit_code=code, error_lines=list(errors)[-30:], finished_at=utcnow())
                elif code == 0:
                    self.db.set_run(row["id"], "finished", exit_code=code, error_lines=[], finished_at=utcnow())
                else:
                    failed = True
                    self.db.set_run(row["id"], "failed", exit_code=code, error_lines=list(errors)[-30:], finished_at=utcnow())
            final = "stopped" if job["cancel"] else ("failed" if failed else "finished")
            self.db.set_experiment_status(experiment_id, final)
            self.queue.task_done()


