#!/usr/bin/env bash
set -euo pipefail

CONFIG="configs/phase1_bc_pusht.yaml"

echo "Launching PushT Diffusion BC with config ${CONFIG}"
lerobot-train --config_path "${CONFIG}" "$@"
