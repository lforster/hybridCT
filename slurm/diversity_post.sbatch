#!/bin/bash
#SBATCH --job-name=mimo40_divpost
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH -G 1


# Diversity demo after training: GPU "deploy recal uq", CPU "compare summary" (--gres=none).
#   sbatch --export=ALL,STAGES="deploy recal uq" slurm/diversity_post.sbatch
#   sbatch --gres=none --export=ALL,STAGES="compare summary" slurm/diversity_post.sbatch
set -euo pipefail
source "${REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$REPO/emulator/mimo"
python make_diversity_variants.py -y config/diversity_40m.yaml --stage ${STAGES:-all} ${ARGS:-}
