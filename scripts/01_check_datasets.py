#!/usr/bin/env python
"""
Dataset sanity checks for lerobot/pusht and lerobot/metaworld_mt50.
Prints sizes, feature keys/dtypes, a sample, and demonstrates filtering MetaWorld to a single task.
"""
from __future__ import annotations

import argparse
from collections import Counter
from typing import Iterable

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset
from lerobot.envs.metaworld import TASK_NAME_TO_ID, TASK_DESCRIPTIONS

task_descriptions_obj = TASK_DESCRIPTIONS
task_id_to_name_obj = {v: k for k, v in TASK_NAME_TO_ID.items()}
description_to_task_name = {desc: name for name, desc in task_descriptions_obj.items()}

def _describe_features(features: dict, prefix: str) -> None:
    print(f"{prefix} features:")
    for name, ft in features.items():
        dtype = ft.get("dtype", "?")
        shape = ft.get("shape", "?")
        print(f"  - {name}: shape={shape}, dtype={dtype}")


def _summarize_sample(sample: dict, prefix: str, limit: int = 8) -> None:
    print(f"{prefix} sample keys (first {limit}):")
    for idx, (k, v) in enumerate(sample.items()):
        if idx >= limit:
            print("  ...")
            break
        try:
            shape = tuple(getattr(v, "shape", []))
        except Exception:
            shape = "n/a"
        print(f"  - {k}: shape={shape}, type={type(v).__name__}")


def _filter_metaworld_episodes(meta: LeRobotDatasetMetadata, task_name: str) -> list[int]:
    target = task_descriptions_obj[task_name]
    episodes: list[int] = []
    for row in meta.episodes:
        ep_idx = int(row.get("episode_index", len(episodes)))
        task_list: Iterable[str] = row.get("tasks", [])
        if target in task_list:
            episodes.append(ep_idx)
    return episodes


def _task_with_most_episodes(meta: LeRobotDatasetMetadata) -> tuple[str | None, int]:
    counts: Counter[str] = Counter()
    for row in meta.episodes:
        task_list: Iterable[str] = row.get("tasks", [])
        counts.update(task_list)
    if not counts:
        return None, 0
    desc, count = counts.most_common(1)[0]
    task_name = description_to_task_name.get(desc, desc)
    return task_name, count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="Seed for deterministic sampling order.")
    parser.add_argument("--max-samples", type=int, default=1, help="Max samples to print per dataset.")
    parser.add_argument(
        "--metaworld-task",
        type=str,
        default="push-v3",
        help="Target task name for filtering MetaWorld (e.g., push-v3, hammer-v3).",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Use StreamingLeRobotDataset for MetaWorld to reduce local disk usage.",
    )
    parser.add_argument(
        "--use-largest-task",
        action="store_true",
        help="Override --metaworld-task with the task that has the most episodes available.",
    )
    args = parser.parse_args()

    # PushT metadata + sample
    pusht_meta = LeRobotDatasetMetadata("lerobot/pusht")
    print(f"\n[pusht] total_episodes={pusht_meta.info['total_episodes']} total_frames={pusht_meta.info['total_frames']}")
    _describe_features(pusht_meta.features, "[pusht]")

    pusht_ds = LeRobotDataset("lerobot/pusht", episodes=list(range(min(args.max_samples, pusht_meta.info["total_episodes"]))))
    for idx in range(min(args.max_samples, len(pusht_ds))):
        _summarize_sample(pusht_ds[idx], f"[pusht] sample #{idx}")

    # MetaWorld metadata + filtering
    mw_meta = LeRobotDatasetMetadata("lerobot/metaworld_mt50")
    total_eps = mw_meta.info["total_episodes"]
    print(f"\n[metaworld] total_episodes={total_eps} total_frames={mw_meta.info['total_frames']}")
    if mw_meta.tasks is not None:
        idx_to_name = {row.task_index: task_id_to_name_obj[row.task_index] for _,row in mw_meta.tasks.iterrows()}
        task_list = [idx_to_name[i] for i in sorted(idx_to_name)]
    else:
        task_list = []
    print(f"[metaworld] available tasks: {task_list} ")
    _describe_features(mw_meta.features, "[metaworld]")

    top_task, top_count = _task_with_most_episodes(mw_meta)
    if top_task:
        print(f"[metaworld] most frequent task: {top_task} ({top_count} episodes)")
        if args.use_largest_task:
            print(f"[metaworld] overriding requested task '{args.metaworld_task}' with '{top_task}'")
            args.metaworld_task = top_task

    filtered_eps = _filter_metaworld_episodes(mw_meta, args.metaworld_task)
    kept_pct = 100 * len(filtered_eps) / total_eps if total_eps else 0.0
    print(f"[metaworld] task={args.metaworld_task} -> {len(filtered_eps)} episodes ({kept_pct:.2f}% of dataset)")

    if not filtered_eps:
        print("[metaworld] No episodes matched the requested task; skipping sample load.")
        return

    sample_eps = filtered_eps[: max(1, args.max_samples)]
    if args.streaming:
        mw_ds = StreamingLeRobotDataset("lerobot/metaworld_mt50", episodes=sample_eps)
    else:
        mw_ds = LeRobotDataset("lerobot/metaworld_mt50", episodes=sample_eps)

    for idx in range(min(args.max_samples, len(mw_ds))):
        _summarize_sample(mw_ds[idx], f"[metaworld] sample #{idx}")


if __name__ == "__main__":
    main()
