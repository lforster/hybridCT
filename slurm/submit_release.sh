#!/bin/bash
# Submit the release-preparation chain (run from the repo root):  bash slurm/submit_release.sh
#   j0 CPU  inputs exclude clouds         (T1 recheck, drop AOD0_WIND20, pick held-out clouds)
#   jd CPU  ood_diagnosis                 (independent; needs output/reptax_40m/bundles)
#   j1 GPU  promote recal uq_single merge_single          after j0
#   j2 CPU  uq_multi_analyze                              after j0
#   jm CPU  array multi case studies 0..N_EXTRA           after j0
#   js CPU  array single case studies 0..N_EXTRA          after j1 (needs the new merged single predictions)
#   j4 CPU  compare calib3d summary                       after all (afterany: runs even if some failed)
#   DIVERSITY=1 (default) also submits the diversity-loss retraining demo (slurm/submit_diversity.sh) after
#   j0; it has its own summary (output/diversity_40m/DIVERSITY_STATUS.md). DIVERSITY=0 skips it. Rerun the
#   release summary afterwards to fold its decision table into RELEASE_STATUS.md:
#     sbatch --gres=none --export=ALL,STAGES=summary slurm/release_prep.sbatch
# Re-submitting is safe: finished work is skipped and only failed / missing pieces rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
Y=emulator/mimo/config/release_40m.yaml
N_EXTRA=$(awk '/^clouds:/{c=1;next} c&&/^[^ #]/{c=0} c&&/n_extra:/{print $2; exit}' "$Y")
N_EXTRA=${N_EXTRA:-6}
P=slurm/release_prep.sbatch
sub() { sbatch --parsable "$@"; }
j0=$(sub --gres=none --cpus-per-task=4 --mem=32G --time=04:00:00 --export=ALL,STAGES="inputs exclude clouds" $P)
jd=$(sub --gres=none --cpus-per-task=8 --mem=64G --time=08:00:00 --export=ALL,STAGES="ood_diagnosis" $P)
j1=$(sub --dependency=afterok:$j0 --export=ALL,STAGES="promote recal uq_single merge_single" $P)
j2=$(sub --gres=none --dependency=afterok:$j0 --export=ALL,STAGES="uq_multi_analyze" $P)
jm=$(sub --array=0-$N_EXTRA --dependency=afterok:$j0 --export=ALL,GROUP=multi slurm/release_cases.sbatch)
js=$(sub --array=0-$N_EXTRA --dependency=afterok:$j1 --export=ALL,GROUP=single slurm/release_cases.sbatch)
j4=$(sub --gres=none --cpus-per-task=8 --mem=64G --time=08:00:00 \
     --dependency=afterany:$jd:$j1:$j2:$jm:$js --export=ALL,STAGES="compare calib3d summary" $P)
echo "inputs/exclude/clouds $j0 | ood_diagnosis $jd | gpu $j1 | multi analyze $j2 | cases multi $jm single $js | final $j4"
if [ "${DIVERSITY:-1}" = 1 ]; then bash slurm/submit_diversity.sh "$j0"; fi
echo "status: emulator/mimo/output/release_40m/RELEASE_STATUS.md (and _FAILED.*.txt for failed stages)"
