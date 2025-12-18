#!/usr/bin/env python
"""
Create a task-filtered LeRobot training config for MetaWorld MT50.

This is used by `scripts/11_train_bc_metaworld_single_task.sh` to:
  - pick all episodes belonging to a given task
  - write a patched YAML config pointing to those episodes
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.envs.metaworld import TASK_DESCRIPTIONS


def find_task_episodes(meta: LeRobotDatasetMetadata, task: str) -> list[int]:
    """Return episode indices whose task description matches `task`."""
    target = TASK_DESCRIPTIONS.get(task, task)
    episodes: list[int] = []
    for row in meta.episodes:
        ep_idx = int(row.get("episode_index", len(episodes)))
        tasks = row.get("tasks", [])
        if target in tasks:
            episodes.append(ep_idx)
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=str, required=True, help="MetaWorld task name, e.g. push-v3.")
    parser.add_argument(
        "--dataset-id",
        type=str,
        default="lerobot/metaworld_mt50",
        help="LeRobot dataset repo id (default: lerobot/metaworld_mt50).",
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path("configs/phase1_bc_metaworld_single_task.yaml"),
        help="Base YAML config to patch.",
    )
    parser.add_argument(
        "--output-config",
        type=Path,
        required=True,
        help="Where to write the patched YAML config.",
    )
    args = parser.parse_args()

    meta = LeRobotDatasetMetadata(args.dataset_id)
    episodes = find_task_episodes(meta, args.task)
    if not episodes:
        available = list(meta.tasks.index)
        raise SystemExit(
            f"No episodes found for task '{args.task}'.\n"
            f"Available tasks (descriptions): {available}\n"
            "Tip: run the dataset check script to inspect available tasks."
        )

    cfg = yaml.safe_load(args.base_config.read_text())
    cfg["dataset"]["episodes"] = episodes

    sanitized = re.sub(r"[^A-Za-z0-9_-]", "-", args.task)
    cfg["output_dir"] = f"outputs/phase1_bc/metaworld_{sanitized}"
    cfg["job_name"] = f"metaworld_{sanitized}_diffusion"
    cfg.setdefault("env", {})
    cfg["env"]["task"] = args.task

    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(yaml.safe_dump(cfg, sort_keys=False))

    print(f"Task: {args.task}")
    print(f"Episodes selected: {len(episodes)}/{meta.info['total_episodes']}")
    print(f"Wrote patched config -> {args.output_config}")


if __name__ == "__main__":
    main()

