#!/bin/bash
#SBATCH --job-name=mimo40_relcase
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
# Case studies for the held-out-cloud 3-D recalibration test (CPU only).
#   task i < n_extra : held-out cloud i (truth + hull mask);  task n_extra : original cloud (skip-done)
#   sbatch --array=0-6 --export=ALL,GROUP=multi slurm/release_cases.sbatch
# RELEASE_YAML selects another release config (e.g. config/release_40m_incloud.yaml).
# Tasks without a chosen cloud warn and exit 0. FORCE=1 redoes finished case studies.
set -euo pipefail
source "${REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$REPO/emulator/mimo"
python run_release_prep.py -y "${RELEASE_YAML:-config/release_40m.yaml}" --stage cases --group "${GROUP:?set GROUP=single|multi}" \
    --task "$SLURM_ARRAY_TASK_ID" $([ "${FORCE:-0}" = 1 ] && echo --force)
