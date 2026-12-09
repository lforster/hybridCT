#!/bin/bash
# Submit the binned reliability analysis (run from the repo root):  bash slurm/submit_binned.sh
#   j1 CPU array  bins       NSHARDS tasks (default 8), each with 8 worker processes
#   j2 CPU        summarize  after j1 (afterany: runs even if some shards failed)
# Re-submitting is safe: finished parts are skipped. FORCE=1 redoes everything.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
mkdir -p logs
N=${NSHARDS:-8}
F=${FORCE:-0}
j1=$(sbatch --parsable --array=0-$((N - 1)) --export=ALL,REPO="$REPO",STAGE=bins,NSHARDS=$N,FORCE=$F slurm/binned_reliability.sbatch)
j2=$(sbatch --parsable --dependency=afterany:$j1 --export=ALL,REPO="$REPO",STAGE=summarize slurm/binned_reliability.sbatch)
echo "bins array $j1 (${N} shards) | summarize $j2"
echo "outputs: emulator/mimo/output/uq_eval_40m/<config>/binned_reliability/"
