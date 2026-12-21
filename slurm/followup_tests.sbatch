#!/bin/bash
#SBATCH --job-name=mimo40_followup
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
# Follow-up tests (run_followup_tests.py). Finished outputs are skipped; --force via ARGS.
#   GPU: sbatch --export=ALL,STAGES="gpu" slurm/followup_tests.sbatch
#   CPU: sbatch --gres=none --export=ALL,STAGES="cpu" slurm/followup_tests.sbatch
#   one: sbatch --export=ALL,STAGES="bias_recal bias_uq bias_compare" slurm/followup_tests.sbatch
set -euo pipefail
source "${REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$REPO/emulator/mimo"
python run_followup_tests.py -y config/followup_40m.yaml --stage ${STAGES:-all} ${ARGS:-}
