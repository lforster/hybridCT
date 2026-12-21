#!/bin/bash
# Diversity-loss retraining demo (run from the repo root):  bash slurm/submit_diversity.sh [AFTER_JOB_ID]
#   s  CPU  setup                       (training configs from the deployed trials; plan.csv)
#   t  GPU  array: one retraining per (base, variant)        after s
#   p  GPU  deploy recal uq                                  after t (afterany: uses whatever finished)
#   c  CPU  compare summary                                  after p (afterany)
# Optional AFTER_JOB_ID makes setup wait for that job (e.g. the release exclude step, so AOD0_WIND20 is
# already out of the UQ templates). Resubmitting is safe: finished work is skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
Y=emulator/mimo/config/diversity_40m.yaml
NB=$(awk -F'[][]' '/^bases:/{n=split($2,a,","); print n; exit}' "$Y")
NV=$(awk '/^variants:/{v=1;next} v&&/^[^ #]/{v=0} v&&/^  [A-Za-z0-9_]+:/{n++} END{print n+0}' "$Y")
N=$(( ${NB:-2} * ${NV:-5} ))
P=slurm/diversity_post.sbatch
dep=${1:+--dependency=afterok:$1}
s=$(sbatch --parsable $dep --gres=none --cpus-per-task=2 --mem=8G --time=00:30:00 --export=ALL,STAGES=setup $P)
t=$(sbatch --parsable --array=0-$((N - 1)) --dependency=afterok:$s slurm/diversity_train.sbatch)
p=$(sbatch --parsable --dependency=afterany:$t --export=ALL,STAGES="deploy recal uq" $P)
c=$(sbatch --parsable --gres=none --dependency=afterany:$p --export=ALL,STAGES="compare summary" $P)
echo "diversity: setup $s | train array $t (0-$((N - 1))) | deploy/recal/uq $p | compare/summary $c"
echo "status: emulator/mimo/output/diversity_40m/DIVERSITY_STATUS.md, D_decision.csv, F_diversity.pdf"
