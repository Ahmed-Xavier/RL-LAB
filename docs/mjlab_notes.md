# mjlab inspection notes

## Inspection source and local limitation

The user cloned mjlab into `RL-LAB/mjlab` and ran `uv run demo`, which created `mjlab/.venv`. I ran the installed Python interpreter with elevated execution to inspect the live registry and task configs. I also ran `train Mjlab-Lift-Cube-Yam --help` with UTF-8 output; it confirmed the nested tyro flags listed below. The API discovers the task registry at runtime and returns HTTP 503 if mjlab is missing from its Python environment.

## Tasks and CLI

`mjlab.tasks` imports task modules to populate the registry. `mjlab.tasks.registry.list_tasks()` returns sorted task IDs; `load_env_cfg(task_id)` returns a deep-copied environment configuration with reward terms in `cfg.rewards`. The checkout's `pyproject.toml` registers `train = "mjlab.scripts.train:main"` and `list-envs = "mjlab.scripts.list_envs:main"`. The CLI is `train TASK_ID`, for example:

```powershell
uv run train Mjlab-Velocity-Flat-Unitree-G1 --env.scene.num-envs 512 --agent.seed 42 --agent.max-iterations 8
```

The project README also demonstrates `uv run train Mjlab-Velocity-Flat-Unitree-G1 --env.scene.num-envs 4096`. For a non-uv install, invoke the installed `train` executable (Windows commonly installs `train.exe`). `train --help` / `train TASK_ID --help` uses tyro configuration flags.

Relevant nested flags found in `src/mjlab/scripts/train.py` and the RSL-RL config:

| Setting | mjlab flag | Source field |
| --- | --- | --- |
| parallel env count | `--env.scene.num-envs` (the CLI docs also show `--num-envs`) | `env.scene.num_envs` |
| seed | `--agent.seed` | `agent.seed` |
| max updates | `--agent.max-iterations` | `agent.max_iterations` |
| rollout length | `--agent.num-steps-per-env` | `agent.num_steps_per_env` |
| learning rate | `--agent.algorithm.learning-rate` | `agent.algorithm.learning_rate` |
| discount | `--agent.algorithm.gamma` | `agent.algorithm.gamma` |
| policy clipping | `--agent.algorithm.clip-param` | `agent.algorithm.clip_param` |
| entropy coefficient | `--agent.algorithm.entropy-coef` | `agent.algorithm.entropy_coef` |
| epochs / minibatches | `--agent.algorithm.num-learning-epochs`, `--agent.algorithm.num-mini-batches` | `num_learning_epochs`, `num_mini_batches` |
| actor / critic widths | `--agent.actor.hidden-dims`, `--agent.critic.hidden-dims` | `hidden_dims` |

There is no CLI field named `total_steps`. The runner converts requested transitions to `ceil(total_steps / (num_envs * steps_per_env))` iterations; actual transitions can exceed the requested count by less than one rollout batch. The CLI config uses `clip_param`, not `clip_range`.

## PPO defaults and G1 task

The RSL-RL base config defaults are seed 42, 24 steps/environment, 300 max iterations, model widths `[128, 128, 128]`, activation `elu`, learning rate `1e-3`, gamma `0.99`, clip parameter `0.2`, entropy coefficient `0.005`, 5 learning epochs, and 4 minibatches. The G1 velocity task specifically overrides actor and critic widths to `[512, 256, 128]` and entropy coefficient to `0.01`; it otherwise sets the listed PPO values to learning rate `1e-3`, gamma `.99`, clip `.2`, 5 epochs and 4 minibatches. The service preserves the core PPO scalar defaults but uses `[128,128]` as its smaller platform network default to suit the 6 GB GPU.

The live local registry contains `Mjlab-Cartpole-Balance`, `Mjlab-Cartpole-Swingup`, `Mjlab-Lift-Cube-Yam`, its RGB/Depth variants, `Mjlab-Multi-Cube-Seg-Yam`, two G1 tracking tasks, G1 flat/rough velocity tasks, and Go1 flat/rough velocity tasks. `Mjlab-Lift-Cube-Yam` is a native manipulation example, with live weights `lift=1.0`, `lift_precise=1.0`, `action_rate_l2=-0.01`, `joint_pos_limits=-10.0`, and `joint_vel_hinge=-0.01`. Its episode length is 20 seconds and its action scales are per-joint. The G1 flat task reward names are `track_linear_velocity`, `track_angular_velocity`, `upright`, `pose`, `body_ang_vel`, `angular_momentum`, `dof_pos_limits`, `action_rate_l2`, `air_time`, `foot_clearance`, `foot_slip`, plus G1-specific `self_collisions`. The `/tasks` endpoint reads exact names and weights from the installed registry rather than hard-coding these values.

No SO-ARM101 task/model/config is present in this mjlab checkout. The demo the user ran loads a pretrained Unitree G1 motion-tracking policy. SO-ARM101 would need a robot asset/config (actuators, joints, observations, resets) and a registered task/reward design before it can be selected for training. The SO-ARM101 mention in mjlab's research page describes external sim-to-real work, not an included task.

Action scale is available as `cfg.actions["joint_pos"].scale`; G1 overrides it to `G1_ACTION_SCALE` (a per-joint mapping), while the generic manipulation task uses a scalar. Episode length is `cfg.episode_length_s`. The runner adapter applies reward weights, enabled flags, episode length, and scalar action scales to a deep-copied registered task config before calling `launch_training`. Per-joint action mappings reject a scalar override rather than flattening it incorrectly.

## Logs and checkpoints

`TrainConfig.log_root` defaults to `logs/rsl_rl`. `launch_training` writes to `{log_root}/{agent.experiment_name}/{timestamp[_run_name]}`; environment and agent snapshots are saved under `params/env.yaml` and `params/agent.yaml`. RSL-RL writes periodic model checkpoints in the selected run directory (the save interval is `agent.save_interval`, task-specific). This platform directs mjlab's log root to the per-seed `checkpoints` folder, so RSL-RL's timestamped run directory and model files remain inside it.

## Unmapped fields

`total_steps` maps to max iterations by ceiling, not an exact native setting. `visualization` is stored only. `num_runs` and `models_per_run` are platform scheduling concepts; each seed is a separate sequential subprocess. SAC is reserved and rejected. Metric parsing is best-effort for text logs; structured JSON lines are normalized exactly, while native RSL-RL versions may log metrics to TensorBoard/W&B instead of stdout.
