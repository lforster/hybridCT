#!/bin/bash
#SBATCH --job-name=mimo40_invgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out

#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH -G 1
#SBATCH --mem=48G

# GPU stages (alt_models counterfactual), one array task per case in config/investigate_40m.yaml.
#   sbatch --array=0-1 slurm/investigate_gpu.sbatch          FORCE=1 redoes outputs
set -euo pipefail
source "${REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$REPO/emulator/mimo"
python investigate_view_failures.py -y config/investigate_40m.yaml --stage ${STAGES:-alt_models counterfactual} \
    --case "${SLURM_ARRAY_TASK_ID:-0}" $([ "${FORCE:-0}" = 1 ] && echo --force)
