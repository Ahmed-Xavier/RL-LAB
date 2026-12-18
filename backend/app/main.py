from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config.presets import get_presets
from app.config.schema import ExperimentConfig
from app.db import Database
from app.runner import JobRunner
from app.trainers.ppo_rsl import PpoRslTrainer

db = Database()
runner = JobRunner(db, PpoRslTrainer(), max_concurrent=1)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await runner.start()
    try:
        yield
    finally:
        if runner.worker_task is not None:
            runner.worker_task.cancel()
            with suppress(asyncio.CancelledError):
                await runner.worker_task


app = FastAPI(title="RL Training Platform API", version="0.1.0", lifespan=lifespan)
frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(frontend_dir / "index.html")


def task_registry():
    """Read task metadata from the installed mjlab registry, without guessing IDs."""
    try:
        import mjlab.tasks  # noqa: F401
        from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
    except ImportError:
        return None
    tasks = []
    for task_id in list_tasks():
        cfg = load_env_cfg(task_id)
        agent = load_rl_cfg(task_id)
        rewards = []
        for name, term in cfg.rewards.items():
            rewards.append({"name": name, "enabled": True, "weight": float(term.weight)})
        tasks.append({
            "task_id": task_id,
            "rewards": rewards,
            "episode_length_s": cfg.episode_length_s,
            "actions": {name: {"scale": term.scale} for name, term in cfg.actions.items()},
            "ppo_defaults": {
                "learning_rate": agent.algorithm.learning_rate,
                "gamma": agent.algorithm.gamma,
                "clip_range": agent.algorithm.clip_param,
                "entropy_coef": agent.algorithm.entropy_coef,
                "epochs": agent.algorithm.num_learning_epochs,
                "minibatches": agent.algorithm.num_mini_batches,
                "steps_per_env": agent.num_steps_per_env,
                "actor_layers": list(agent.actor.hidden_dims),
                "critic_layers": list(agent.critic.hidden_dims),
            },
        })
    return tasks


@app.get("/tasks")
def tasks():
    registered = task_registry()
    if registered is None:
        raise HTTPException(503, "mjlab is not installed in the API Python environment")
    return registered


@app.get("/presets")
def presets():
    return get_presets()


@app.post("/experiments", status_code=202)
async def create_experiment(cfg: ExperimentConfig):
    registered = task_registry()
    if registered is None:
        raise HTTPException(503, "mjlab is not installed in the API Python environment")
    task = next((item for item in registered if item["task_id"] == cfg.task_id), None)
    if task is None:
        raise HTTPException(422, f"Unknown mjlab task_id: {cfg.task_id}")
    actual_names = {term["name"] for term in task["rewards"]}
    if cfg.rewards and {r.name for r in cfg.rewards} != actual_names:
        raise HTTPException(422, "Rewards must list exactly the terms registered by the selected task")
    if cfg.action_scale is not None and any(isinstance(item["scale"], dict) for item in task["actions"].values()):
        raise HTTPException(422, "This task uses per-joint action scales; scalar action_scale is not supported")
    exp_id = await runner.submit(cfg)
    warning_list = ["num_envs above 1024 may exceed available VRAM"] if cfg.num_envs > 1024 else []
    return {"id": exp_id, "status": "queued", "queue_position": runner.queue.qsize(), "warnings": warning_list}


@app.get("/experiments")
def experiments():
    return db.list_experiments()


@app.get("/experiments/{experiment_id}")
def experiment(experiment_id: str):
    value = db.get_experiment(experiment_id)
    if value is None:
        raise HTTPException(404, "Experiment not found")
    return value


@app.get("/experiments/{experiment_id}/metrics")
def metrics(experiment_id: str):
    value = db.get_experiment(experiment_id)
    if value is None:
        raise HTTPException(404, "Experiment not found")
    rows = []
    for run in value["runs"]:
        path = Path(run["directory"]) / "metrics.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as f:
                rows.extend({"run_index": run["run_index"], "seed": run["seed"], **json.loads(line)} for line in f if line.strip())
    return rows


@app.post("/experiments/{experiment_id}/stop")
async def stop(experiment_id: str):
    if not await runner.stop(experiment_id):
        raise HTTPException(409, "Experiment is not active")
    return {"id": experiment_id, "status": "stopping"}

