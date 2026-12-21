#!/bin/bash
# True-COT cloud-mask rerun from the existing uq_eval_40m caches (run from the repo root):
#     bash slurm/submit_truemask.sh
#   j1 CPU array (4)      run_uq_analysis.py --stage analyze per config   -> T1-T6, F1-F10
#   j2 CPU array (N)      binned reliability, bins stage (TRUEMASK=1)      -> parts   (parallel with j1)
#   j3 CPU                binned summarize after j2                        -> T7-T10, F11-F13
#   j4 CPU                comparison + manuscript figures after j1 and j3
# Outputs go to emulator/mimo/output/uq_eval_40m_truemask/ and output/manuscript_40m_truemask/;
# the union-mask results in output/uq_eval_40m/ are not touched. No GPU, no inference.
# Re-submitting is safe: finished configs/parts are skipped. FORCE=1 redoes everything.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
mkdir -p logs
N=${NSHARDS:-8}
F=${FORCE:-0}
j1=$(sbatch --parsable --export=ALL,REPO="$REPO",FORCE=$F slurm/truemask_analysis.sbatch)
j2=$(sbatch --parsable --job-name=mimo40_tmask_bin --array=0-$((N - 1)) \
     --export=ALL,REPO="$REPO",TRUEMASK=1,STAGE=bins,NSHARDS=$N,FORCE=$F slurm/binned_reliability.sbatch)
j3=$(sbatch --parsable --job-name=mimo40_tmask_binsum --dependency=afterany:$j2 \
     --export=ALL,REPO="$REPO",TRUEMASK=1,STAGE=summarize slurm/binned_reliability.sbatch)
j4=$(sbatch --parsable --dependency=afterany:$j1:$j3 --export=ALL,REPO="$REPO" slurm/truemask_post.sbatch)
echo "analysis array $j1 (4 configs) | bins array $j2 (${N} shards) | summarize $j3 | post $j4"
echo "outputs: emulator/mimo/output/uq_eval_40m_truemask/<config>/{tables,figures,binned_reliability}/"
echo "         emulator/mimo/output/uq_eval_40m_truemask/mask_comparison/MASK_COMPARISON.md"
echo "         emulator/mimo/output/manuscript_40m_truemask/uq_stratified.png, uq_binned.png"
