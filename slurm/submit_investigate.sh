#!/bin/bash
# Submit the view-failure investigation (run from the repo root):  bash slurm/submit_investigate.sh
#   j1 CPU  locate inputs                  (UQ caches + scene files)
#   j2 GPU  array: alt_models counterfactual, one task per case
#   j3 CPU  summary                        after both (afterany: runs even if some failed)
# Re-submitting is safe: finished outputs are skipped. FORCE=1 redoes everything.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
N=$(grep -c "^- name:" emulator/mimo/config/investigate_40m.yaml)
F=${FORCE:-0}
j1=$(sbatch --parsable --export=ALL,STAGES="locate inputs",FORCE=$F slurm/investigate_cpu.sbatch)
j2=$(sbatch --parsable --array=0-$((N - 1)) --export=ALL,FORCE=$F slurm/investigate_gpu.sbatch)
j3=$(sbatch --parsable --dependency=afterany:$j1:$j2 --export=ALL,STAGES=summary slurm/investigate_cpu.sbatch)
echo "cpu $j1 | gpu array $j2 (${N} cases) | summary $j3"
echo "report: emulator/mimo/output/investigate_40m/INVESTIGATE_STATUS.md"
