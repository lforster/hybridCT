#!/bin/bash
#SBATCH --job-name=mimo40_tmask_post
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# After the true-mask analysis and binned jobs: union vs true comparison and the manuscript figures
# (Fig. 8 stratified, Fig. 9 binned) for the true-COT mask. Missing inputs are skipped with a warning.
set -uo pipefail                       # no -e: one failed step should not stop the others
REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/slurm/env.sh"
cd "$REPO/emulator/mimo"
echo "[truemask-post] cwd=$(pwd)"
python compare_cloud_masks.py --union-root output/uq_eval_40m --true-root output/uq_eval_40m_truemask \
    --out output/uq_eval_40m_truemask/mask_comparison || echo "[WARN] compare_cloud_masks.py failed"
python make_fig_stratified.py --uq-root output/uq_eval_40m_truemask --out output/manuscript_40m_truemask \
    || echo "[WARN] make_fig_stratified.py failed"
python make_fig_binned.py --uq-root output/uq_eval_40m_truemask --out output/manuscript_40m_truemask \
    || echo "[WARN] make_fig_binned.py failed"
echo "[truemask-post] outputs: output/uq_eval_40m_truemask/mask_comparison/, output/manuscript_40m_truemask/"
