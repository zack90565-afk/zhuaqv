#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_HOME="${CONDA_HOME:-$HOME/anaconda3}"
ENV_NAME="${1:-pinn_openarm}"

source "${CONDA_HOME}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

# Prefer the Conda C++ runtime so matplotlib/Qt extensions resolve against the env.
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export OPENARM_FORCE_CPU="${OPENARM_FORCE_CPU:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:--1}"

cd "${ROOT_DIR}"
python -c "from openarm_control.config import build_hover_run_config; from openarm_control.hover_runner import main; main(config=build_hover_run_config(headless=True, record_video=False))"
