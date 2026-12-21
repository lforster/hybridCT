#!/bin/bash
#SBATCH --job-name=mimo40_n705v
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# n705 (-70.5) repair study: clamp vs next-best trial vs both, then a side-by-side comparison.
#   sbatch --export=ALL slurm/n705_variants.sbatch
#   sbatch --export=ALL,STAGES="uq compare" slurm/n705_variants.sbatch      # resume after setup/recal
#   sbatch --export=ALL,ARGS="--run trial_025" slurm/n705_variants.sbatch   # a different alternative trial
set -euo pipefail
source "${REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$REPO/emulator/mimo"
python make_n705_variants.py --stage ${STAGES:-all} ${ARGS:-}
