#!/bin/bash
#SBATCH --job-name=mimo40_release
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
# Release preparation (run_release_prep.py). Finished outputs are skipped; --force via ARGS.
#   GPU: sbatch --export=ALL,STAGES="promote recal uq_single merge_single" slurm/release_prep.sbatch
#   CPU: sbatch --gres=none --export=ALL,STAGES="inputs exclude clouds" slurm/release_prep.sbatch
# RELEASE_YAML selects another release config (e.g. config/release_40m_incloud.yaml).
# Normally submitted by slurm/submit_release.sh.
set -euo pipefail
source "${REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$REPO/emulator/mimo"
python run_release_prep.py -y "${RELEASE_YAML:-config/release_40m.yaml}" --stage ${STAGES:-all} ${ARGS:-}
