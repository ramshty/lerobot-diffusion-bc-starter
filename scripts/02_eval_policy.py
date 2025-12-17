#!/usr/bin/env python
"""
Evaluation harness for PushT and MetaWorld single-task.
Supports random policy baseline or loading a DiffusionPolicy checkpoint.
Prints average return and success rate.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.envs.configs import MetaworldEnv, PushtEnv
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import close_envs
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.scripts.lerobot_eval import eval_policy


def _build_env(env_name: str, task: str, batch_size: int):
    if env_name == "pusht":
        cfg = PushtEnv()
    elif env_name == "metaworld":
        cfg = MetaworldEnv(task=task)
    else:
        raise ValueError(f"Unsupported env '{env_name}'")
    envs = make_env(cfg, n_envs=batch_size)
    suite, env_map = next(iter(envs.items()))
    return cfg, envs, env_map[0]


def _dataset_id(env_name: str) -> str:
    return "lerobot/pusht" if env_name == "pusht" else "lerobot/metaworld_mt50"


def _random_rollouts(env, episodes: int, seed: int) -> Tuple[float, float]:
    np.random.seed(seed)
    returns: list[float] = []
    successes: list[bool] = []
    rewards_acc = np.zeros(env.num_envs)
    success_acc = np.zeros(env.num_envs, dtype=bool)
    env.reset(seed=seed)

    while len(returns) < episodes:
        action = env.action_space.sample()
        _, reward, terminated, truncated, info = env.step(action)
        rewards_acc += reward
        done_mask = np.logical_or(terminated, truncated)
        if "final_info" in info:
            finals = info["final_info"]
            for idx, final in enumerate(finals):
                if final is not None:
                    done_mask[idx] = True
                    success_acc[idx] = success_acc[idx] or bool(final.get("is_success", False))

        for idx, finished in enumerate(done_mask):
            if finished and len(returns) < episodes:
                returns.append(float(rewards_acc[idx]))
                successes.append(bool(success_acc[idx]))
                rewards_acc[idx] = 0.0
                success_acc[idx] = False
    avg_return = float(np.mean(returns)) if returns else 0.0
    success_rate = float(np.mean(successes)) if successes else 0.0
    return avg_return, success_rate


def evaluate_checkpoint(env_name: str, task: str, checkpoint: Path, episodes: int, seed: int, batch_size: int):
    env_cfg, envs, vec_env = _build_env(env_name, task, batch_size)
    ds_meta = LeRobotDatasetMetadata(_dataset_id(env_name))

    policy = DiffusionPolicy.from_pretrained(checkpoint)
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=checkpoint, dataset_stats=ds_meta.stats
    )
    env_pre, env_post = make_env_pre_post_processors(env_cfg, policy.config)

    result = eval_policy(
        env=vec_env,
        policy=policy,
        env_preprocessor=env_pre,
        env_postprocessor=env_post,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        n_episodes=episodes,
        start_seed=seed,
    )
    per_episode = result["per_episode"]
    avg_return = float(np.mean([ep["sum_reward"] for ep in per_episode])) if per_episode else 0.0
    success_rate = float(np.mean([ep["success"] for ep in per_episode])) if per_episode else 0.0
    close_envs(envs)
    return avg_return, success_rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=["pusht", "metaworld"], required=True, help="Environment to evaluate.")
    parser.add_argument("--task", type=str, default="push-v3", help="MetaWorld task (ignored for PushT).")
    parser.add_argument("--checkpoint", type=Path, help="Path to DiffusionPolicy checkpoint directory.")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to roll out.")
    parser.add_argument("--batch-size", type=int, default=4, help="Vectorized env batch size.")
    parser.add_argument("--random-policy", action="store_true", help="Use random actions instead of a checkpoint.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for reproducibility.")
    args = parser.parse_args()

    if not args.random_policy and not args.checkpoint:
        raise ValueError("Provide --checkpoint or pass --random-policy for a baseline.")

    batch_size = min(args.batch_size, args.episodes)

    if args.random_policy:
        env_cfg, envs, vec_env = _build_env(args.env, args.task, batch_size)
        avg_return, success_rate = _random_rollouts(vec_env, args.episodes, args.seed)
        close_envs(envs)
    else:
        avg_return, success_rate = evaluate_checkpoint(
            env_name=args.env,
            task=args.task,
            checkpoint=args.checkpoint,
            episodes=args.episodes,
            seed=args.seed,
            batch_size=batch_size,
        )

    print("\n=== Eval results ===")
    print(f"env: {args.env} task: {args.task}")
    print(f"episodes: {args.episodes} batch_size: {batch_size}")
    print(f"avg_return: {avg_return:.3f}")
    print(f"success_rate: {success_rate:.3f}")


if __name__ == "__main__":
    main()
