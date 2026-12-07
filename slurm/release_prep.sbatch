#!/bin/bash
#SBATCH --job-name=mimo40_release
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH -G 1
#SBATCH --mem=48G


# Release preparation (run_release_prep.py). Finished outputs are skipped; --force via ARGS.
#   GPU: sbatch --export=ALL,STAGES="promote recal uq_single merge_single" slurm/release_prep.sbatch
#   CPU: sbatch --gres=none --export=ALL,STAGES="inputs exclude clouds" slurm/release_prep.sbatch
# Normally submitted by slurm/submit_release.sh.
set -euo pipefail
source "${REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$REPO/emulator/mimo"
python run_release_prep.py -y config/release_40m.yaml --stage ${STAGES:-all} ${ARGS:-}
