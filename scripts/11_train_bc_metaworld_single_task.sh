#!/usr/bin/env bash
set -euo pipefail

TASK="push-v3"
declare -a EXTRA_ARGS=()
while (($#)); do
  case "$1" in
    --task)
      TASK="$2"
      shift 2
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
 done

BASE_CFG="configs/phase1_bc_metaworld_single_task.yaml"
TMP_CFG="$(mktemp /tmp/phase1_bc_metaworld_XXXX.yaml)"

python - <<PY
import re
from pathlib import Path

import yaml

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.envs.metaworld import TASK_DESCRIPTIONS

task = "${TASK}"
base_cfg = Path("${BASE_CFG}")
tmp_cfg = Path("${TMP_CFG}")

meta = LeRobotDatasetMetadata("lerobot/metaworld_mt50")
target = TASK_DESCRIPTIONS.get(task, task)
episodes = []
for row in meta.episodes:
    ep_idx = int(row.get("episode_index", len(episodes)))
    tasks = row.get("tasks", [])
    if target in tasks:
        episodes.append(ep_idx)

if not episodes:
    available = list(meta.tasks.index)
    raise SystemExit(
        f"No episodes found for task '{task}'.\n"
        f"Available tasks (descriptions): {available}\n"
        "Tip: run the dataset check script to inspect available tasks."
    )

cfg = yaml.safe_load(base_cfg.read_text())
cfg["dataset"]["episodes"] = episodes
sanitized = re.sub(r"[^A-Za-z0-9_-]", "-", task)
cfg["output_dir"] = f"outputs/phase1_bc/metaworld_{sanitized}"
cfg["job_name"] = f"metaworld_{sanitized}_diffusion"
cfg.setdefault("env", {})
cfg["env"]["task"] = task

tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"Task: {task}")
print(f"Episodes selected: {len(episodes)}/{meta.info['total_episodes']}")
print(f"Wrote patched config -> {tmp_cfg}")
PY

echo "Launching MetaWorld Diffusion BC for task '${TASK}' with config ${TMP_CFG}"
if ((${#EXTRA_ARGS[@]})); then
  lerobot-train --config_path "${TMP_CFG}" "${EXTRA_ARGS[@]}"
else
  lerobot-train --config_path "${TMP_CFG}"
fi

# Cleanup temp config
rm -f "${TMP_CFG}"
