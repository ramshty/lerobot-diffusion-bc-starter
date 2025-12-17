#!/usr/bin/env python
"""
Smoke-test the simulation environments: PushT and MetaWorld single-task.
Resets and steps random actions, printing observation/action shapes.
"""
from __future__ import annotations

import argparse
import numpy as np

from lerobot.envs.configs import MetaworldEnv, PushtEnv
from lerobot.envs.factory import make_env
from lerobot.envs.utils import close_envs


def _print_obs_shapes(obs: dict) -> None:
    for key, val in obs.items():
        arr = np.array(val)
        print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}")


def _run_env(env_cfg, steps: int, seed: int) -> None:
    envs = make_env(env_cfg, n_envs=1)
    suite, env_map = next(iter(envs.items()))
    vec_env = env_map[0]

    print(f"\n[{suite}] reset()")
    obs, info = vec_env.reset(seed=seed)
    _print_obs_shapes(obs)
    print(f"  info keys: {list(info.keys())}")

    for t in range(steps):
        action = vec_env.action_space.sample()
        obs, reward, terminated, truncated, info = vec_env.step(action)
        if t == 0:
            print(f"step 0 -> reward {reward}, terminated {terminated}, truncated {truncated}")
    print(f"Completed {steps} random steps for {suite}.")
    close_envs(envs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10, help="Number of random steps per env.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for resets/action sampling.")
    parser.add_argument(
        "--metaworld-task",
        type=str,
        default="push-v3",
        help="MetaWorld task name (e.g., push-v3, hammer-v3).",
    )
    args = parser.parse_args()

    pusht_cfg = PushtEnv()
    metaworld_cfg = MetaworldEnv(task=args.metaworld_task)

    _run_env(pusht_cfg, args.steps, args.seed)
    _run_env(metaworld_cfg, args.steps, args.seed + 1)


if __name__ == "__main__":
    main()
