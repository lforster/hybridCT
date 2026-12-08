#!/bin/bash
#SBATCH --job-name=mimo40_invcpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# CPU stages of investigate_view_failures.py (default: locate inputs; STAGES=summary for the report).
#   sbatch --export=ALL,STAGES="locate inputs" slurm/investigate_cpu.sbatch      FORCE=1 redoes outputs
set -euo pipefail
source "${REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$REPO/emulator/mimo"
python investigate_view_failures.py -y config/investigate_40m.yaml --stage ${STAGES:-locate inputs} \
    $([ "${FORCE:-0}" = 1 ] && echo --force)
