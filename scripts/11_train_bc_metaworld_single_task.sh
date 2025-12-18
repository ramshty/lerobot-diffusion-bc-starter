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
# NOTE: macOS/BSD `mktemp` requires the template to end with X's.
# We don't need a .yaml suffix for lerobot-train `--config_path`.
TMP_CFG="$(mktemp "${TMPDIR:-/tmp}/phase1_bc_metaworld_XXXXXX")"

python scripts/prepare_metaworld_single_task_config.py \
  --task "${TASK}" \
  --dataset-id "lerobot/metaworld_mt50" \
  --base-config "${BASE_CFG}" \
  --output-config "${TMP_CFG}"

echo "Launching MetaWorld Diffusion BC for task '${TASK}' with config ${TMP_CFG}"
if ((${#EXTRA_ARGS[@]})); then
  lerobot-train --config_path "${TMP_CFG}" "${EXTRA_ARGS[@]}"
else
  lerobot-train --config_path "${TMP_CFG}"
fi

# Cleanup temp config
rm -f "${TMP_CFG}"
