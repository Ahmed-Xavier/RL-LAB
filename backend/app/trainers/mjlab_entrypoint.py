"""Apply platform settings to the registered mjlab task and launch RSL-RL."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--log-root", required=True)
    args = parser.parse_args()

    import mjlab.tasks  # noqa: F401
    from mjlab.scripts.train import TrainConfig, launch_training

    payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = TrainConfig.from_task(args.task)
    cfg.env.scene.num_envs = payload["num_envs"]
    cfg.env.seed = args.seed
    cfg.agent.seed = args.seed
    if payload.get("steps_per_env") is not None:
        cfg.agent.num_steps_per_env = payload["steps_per_env"]
    if payload.get("learning_rate") is not None:
        cfg.agent.algorithm.learning_rate = payload["learning_rate"]
    if payload.get("gamma") is not None:
        cfg.agent.algorithm.gamma = payload["gamma"]
    if payload.get("clip_range") is not None:
        cfg.agent.algorithm.clip_param = payload["clip_range"]
    if payload.get("entropy_coef") is not None:
        cfg.agent.algorithm.entropy_coef = payload["entropy_coef"]
    if payload.get("epochs") is not None:
        cfg.agent.algorithm.num_learning_epochs = payload["epochs"]
    if payload.get("minibatches") is not None:
        cfg.agent.algorithm.num_mini_batches = payload["minibatches"]
    rollout = payload["num_envs"] * cfg.agent.num_steps_per_env
    cfg.agent.max_iterations = max(1, (payload["total_steps"] + rollout - 1) // rollout)
    if payload.get("network_layers") is not None:
        cfg.agent.actor.hidden_dims = tuple(payload["network_layers"])
        cfg.agent.critic.hidden_dims = tuple(payload["network_layers"])
    cfg.log_root = args.log_root

    if payload.get("episode_length_s") is not None:
        cfg.env.episode_length_s = payload["episode_length_s"]
    if payload.get("action_scale") is not None:
        for action in cfg.env.actions.values():
            if isinstance(action.scale, dict):
                raise ValueError("This task uses per-joint action scales; scalar action_scale cannot be applied safely")
            action.scale = payload["action_scale"]

    requested_rewards = payload.get("rewards", [])
    if requested_rewards:
        terms = cfg.env.rewards
        if {r["name"] for r in requested_rewards} != set(terms):
            raise ValueError("Submitted reward terms do not match this task configuration")
        for item in requested_rewards:
            terms[item["name"]].weight = item["weight"] if item["enabled"] else 0.0

    launch_training(args.task, cfg)


if __name__ == "__main__":
    main()
