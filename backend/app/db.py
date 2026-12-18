"""SQLite persistence for experiments and individual seed runs."""
import json
import sqlite3
from pathlib import Path
from typing import Any


class Database:
    def __init__(self, path: str = "runs/platform.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize(self):
        with self.connect() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY, config_json TEXT NOT NULL, status TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT NOT NULL,
                run_index INTEGER NOT NULL, seed INTEGER NOT NULL, status TEXT NOT NULL,
                exit_code INTEGER, error_lines TEXT NOT NULL DEFAULT '[]', directory TEXT NOT NULL,
                started_at TEXT, finished_at TEXT,
                FOREIGN KEY(experiment_id) REFERENCES experiments(id)
            );
            """)

    def create_experiment(self, experiment_id: str, config: dict[str, Any], runs: list[dict[str, Any]]):
        with self.connect() as c:
            c.execute("INSERT INTO experiments(id,config_json,status) VALUES(?,?,?)", (experiment_id, json.dumps(config), "queued"))
            c.executemany("INSERT INTO runs(experiment_id,run_index,seed,status,directory) VALUES(?,?,?,?,?)", [
                (experiment_id, item["run_index"], item["seed"], "queued", item["directory"]) for item in runs
            ])

    def set_run(self, run_id: int, status: str, **fields):
        allowed = {"exit_code", "error_lines", "started_at", "finished_at"}
        assignments = ["status=?"]
        values: list[Any] = [status]
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"Unsupported run field: {key}")
            assignments.append(f"{key}=?")
            values.append(json.dumps(value) if key == "error_lines" else value)
        values.append(run_id)
        with self.connect() as c:
            c.execute(f"UPDATE runs SET {', '.join(assignments)} WHERE id=?", values)

    def set_experiment_status(self, experiment_id: str, status: str):
        with self.connect() as c:
            c.execute("UPDATE experiments SET status=? WHERE id=?", (status, experiment_id))

    def get_experiment(self, experiment_id: str):
        with self.connect() as c:
            exp = c.execute("SELECT * FROM experiments WHERE id=?", (experiment_id,)).fetchone()
            if exp is None:
                return None
            runs = c.execute("SELECT * FROM runs WHERE experiment_id=? ORDER BY id", (experiment_id,)).fetchall()
        result = dict(exp)
        result["config"] = json.loads(result.pop("config_json"))
        result["runs"] = [dict(row) | {"error_lines": json.loads(row["error_lines"])} for row in runs]
        return result

    def list_experiments(self):
        with self.connect() as c:
            ids = [r[0] for r in c.execute("SELECT id FROM experiments ORDER BY created_at DESC")]
        return [self.get_experiment(i) for i in ids]

