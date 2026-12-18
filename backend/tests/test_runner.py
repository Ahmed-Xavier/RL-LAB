import asyncio
import json
import sys

from app.config.schema import ExperimentConfig
from app.db import Database
from app.runner import JobRunner
from app.trainers.base import Trainer


class FakeTrainer(Trainer):
    def build_command(self, cfg, seed, log_dir):
        if cfg.task_id == "fake_fail":
            return [sys.executable, "-c", "print('intentional failure'); raise SystemExit(7)"]
        if cfg.task_id == "fake_slow":
            return [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"]
        return [sys.executable, "-c", "print('{\"step\": 1, \"mean_reward\": 2.5}'); print('done')"]

    def parse_metrics(self, line):
        try:
            value = json.loads(line)
            return value if "mean_reward" in value else None
        except json.JSONDecodeError:
            return None


def test_status_and_metrics(tmp_path):
    async def run():
        db = Database(str(tmp_path / "db.sqlite"))
        runner = JobRunner(db, FakeTrainer(), runs_root=str(tmp_path / "runs"))
        await runner.start()
        cfg = ExperimentConfig(task_id="fake", total_steps=2000, num_envs=1, steps_per_env=4, minibatches=4)
        exp_id = await runner.submit(cfg)
        await runner.queue.join()
        exp = db.get_experiment(exp_id)
        assert exp["status"] == "finished"
        assert exp["runs"][0]["status"] == "finished"
        metric = tmp_path / "runs" / exp_id / "1" / "42" / "metrics.jsonl"
        assert json.loads(metric.read_text().splitlines()[0])["mean_reward"] == 2.5
        runner.worker_task.cancel()
    asyncio.run(run())


def test_failed_status_and_exit_code(tmp_path):
    async def run():
        db = Database(str(tmp_path / "db.sqlite"))
        runner = JobRunner(db, FakeTrainer(), runs_root=str(tmp_path / "runs"))
        await runner.start()
        exp_id = await runner.submit(ExperimentConfig(task_id="fake_fail", total_steps=2000))
        await runner.queue.join()
        exp = db.get_experiment(exp_id)
        assert exp["status"] == "failed"
        assert exp["runs"][0]["status"] == "failed"
        assert exp["runs"][0]["exit_code"] == 7
        assert "intentional failure" in exp["runs"][0]["error_lines"]
        runner.worker_task.cancel()
    asyncio.run(run())


def test_stop_running_process(tmp_path):
    async def run():
        db = Database(str(tmp_path / "db.sqlite"))
        runner = JobRunner(db, FakeTrainer(), runs_root=str(tmp_path / "runs"))
        await runner.start()
        exp_id = await runner.submit(ExperimentConfig(task_id="fake_slow", total_steps=2000))
        for _ in range(100):
            exp = db.get_experiment(exp_id)
            if exp["runs"][0]["status"] == "running":
                break
            await asyncio.sleep(0.05)
        assert await runner.stop(exp_id)
        await runner.queue.join()
        exp = db.get_experiment(exp_id)
        assert exp["status"] == "stopped"
        assert exp["runs"][0]["status"] == "stopped"
        runner.worker_task.cancel()
    asyncio.run(run())
