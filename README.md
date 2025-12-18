# RL-100 Phase 0/1 (LeRobot Diffusion BC)

This repo provides a runnable scaffold for Phase 0 (infra + data sanity) and Phase 1 (Diffusion Behavior Cloning π₀) using the Hugging Face **LeRobot** stack. Everything is scripted to work on Apple Silicon or Linux with CLI entrypoints.

## Quickstart (conda + uv)
This repo is set up to use your **conda** environment (e.g. `RL-100`) and install Python deps via **uv** (fast pip replacement).

1) Create and activate a fresh conda env (Python 3.10–3.13 only; PyTorch <2.8 lacks wheels for 3.14+)
```bash
conda create -n RL-100 python=3.10 -y
conda activate RL-100
```

2) Clone LeRobot locally and install it editable via uv (matches the official LeRobot README; ensures data files such as `metaworld_config.json` are present)
```bash
git clone https://github.com/huggingface/lerobot.git ~/code/lerobot
cd ~/code/lerobot
pip install -U uv  # once per env
uv pip install -e ".[metaworld,pusht]"
cd /Users/ramyhatimy/Desktop/RL-100
```

3) Install uv in the env (if missing) and install RL-100 deps (editable + dev)
```bash
pip install -U uv
uv pip install -e ".[dev]"
```

4) Sanity check
```bash
python scripts/00_setup_verify.py
```

### Fallback: conda + pip only
*(Same Python 3.10–3.13 requirement applies; torch hasn’t released wheels for CPython 3.14 yet.)*
```bash
conda activate RL-100
# Step 2: install LeRobot from source (same as above)
git clone https://github.com/huggingface/lerobot.git ~/code/lerobot
cd ~/code/lerobot
pip install -e ".[metaworld,pusht]"
cd /Users/ramyhatimy/Desktop/RL-100

# Step 3: install RL-100 deps with pip
pip install -U pip wheel setuptools
pip install -r requirements.txt
pip install -e ".[dev]"
python scripts/00_setup_verify.py
# Step 5: copy .env.example → .env and set HUGGINGFACE_HUB_TOKEN like above
```

## Phase 0: Infra & Data Sanity
- `python scripts/00_setup_verify.py` — prints Python, torch, device (cuda/mps/cpu), OS, and import checks.
- `python scripts/00_check_envs.py --metaworld-task assembly-v3 --steps 10` — runs PushT + MetaWorld resets/steps with random actions, prints obs/action shapes.
- `python scripts/01_check_datasets.py --metaworld-task "Bypass a wall and press a button"  --max-samples 2` — wrapper that sources `.env` (HF token) and then runs `scripts/01_check_datasets.py` to load `lerobot/pusht` + `lerobot/metaworld_mt50`, print sizes/keys/dtypes, and demonstrate single-task filtering.

## Phase 1: Diffusion BC π₀
- Configs live in `configs/`:
  - `configs/phase1_bc_pusht.yaml`
  - `configs/phase1_bc_metaworld_single_task.yaml`
- Training commands (single-line, end-to-end):
  - PushT: `bash scripts/10_train_bc_pusht.sh`
  - MetaWorld single-task: `bash scripts/11_train_bc_metaworld_single_task.sh --task push-v3`
    - The script auto-computes episode indices for the requested task before launching training.
- Checkpoints land under `outputs/phase1_bc/<env>/...`.

## Evaluation
Run a random baseline or a checkpoint:
```bash
python scripts/02_eval_policy.py --env pusht --episodes 5 --random-policy
python scripts/02_eval_policy.py --env pusht --checkpoint outputs/phase1_bc/pusht/checkpoints/latest --episodes 10
python scripts/02_eval_policy.py --env metaworld --task assembly-v3 --checkpoint <path> --episodes 20
```
Outputs include average return and success rate.

## Troubleshooting / Apple Silicon
- Use `--policy.device=cpu` or `mps` in configs if CUDA is unavailable.
- Headless rendering:
  - PushT runs headless by default.
  - MetaWorld uses mujoco; on macOS set `MUJOCO_GL=osmesa` or `MUJOCO_GL=glfw` depending on driver. If rendering crashes, retry with `MUJOCO_GL=osmesa`.
- If wheels are missing for your architecture, install with `uv pip install --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision` (or pip fallback if you prefer).

## Layout
- `scripts/00_setup_verify.py` — env + deps report.
- `scripts/00_check_envs.py` — PushT + MetaWorld env smoke tests.
- `scripts/run_check_datasets.sh` / `scripts/01_check_datasets.py` — dataset load/print + MetaWorld task filter utility, with the shell wrapper auto-loading `.env`.
- `scripts/02_eval_policy.py` — eval harness (random or checkpoint) for PushT/MetaWorld.
- `scripts/10_train_bc_pusht.sh` — Diffusion BC π₀ on PushT (DDIM, K=16).
- `scripts/11_train_bc_metaworld_single_task.sh` — Diffusion BC π₀ on a filtered MetaWorld task.
- `configs/phase1_bc_*.yaml` — training configs.
- `pyproject.toml` / `requirements.txt` — package metadata and dependency pins.
- `scripts/install_uv.sh` — helper installer if uv is missing.

## Notes
- Training uses LeRobot DiffusionPolicy (ε-prediction, DDIM, K=16 inference steps) with condition encoders included.
- MetaWorld training is single-task to avoid multi-task interference; the helper script filters episodes automatically.
- All scripts accept `--help` and `--seed` to make runs reproducible.
