# mjlab RL training platform

Backend schema, sequential job runner, API, and browser console for PPO experiments. Training runs in separate subprocesses, one seed at a time.

## Install

```powershell
uv pip install --python mjlab\.venv\Scripts\python.exe -e backend
```

This installs the API and registers the SO-ARM101 task plugin in the same environment created when you ran uv run demo. If you use a different mjlab environment, install the backend package there and set MJLAB_PYTHON to its Python executable. The default runner detects the local mjlab venv under this repository.

## Launch

```powershell
uv run --no-sync --project mjlab python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 for the training console. It defaults to Mjlab-Lift-Cube-SO101; task rewards and PPO defaults load from the mjlab registry. The integrated SO-ARM101 task is a cube reach, grasp, and lift environment. Its model/config source and Apache-2.0 attribution are in backend/so101_mjlab/.

Tasks can also be listed with GET http://127.0.0.1:8000/tasks. Start a quick test directly (replace the task_id with an ID returned by that endpoint):

```powershell
curl.exe -X POST http://127.0.0.1:8000/experiments -H "Content-Type: application/json" -d '{"task_id":"Mjlab-Lift-Cube-SO101","total_steps":2000,"num_envs":64,"num_runs":1,"models_per_run":1}'
```

This requests about 2,000 transitions; the runner rounds to complete PPO rollouts. Use `GET /experiments/{id}` and `GET /experiments/{id}/metrics` to inspect it. `POST /experiments/{id}/stop` terminates its active process tree.

See [mjlab inspection notes](docs/mjlab_notes.md) for CLI mappings and PPO defaults.
