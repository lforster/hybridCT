#!/bin/bash
# In-cloud recalibration rerun (run from the repo root):   bash slurm/submit_incloud.sh
# Refits the per-view recalibration on in-cloud pixels (true COT >= 0.05) and reruns every calibrated
# downstream product into parallel *_incloud output trees; the union-fit results are not touched.
#   j0 CPU        setup: configs + held-out cloud list                       (make_incloud_configs.py)
#   j1 GPU        recalibration on in-cloud pixels -> calibration_incloud.json (after j0)
#   j2 GPU array  UQ predictions single_cal / multi_cal (new caches)          (after j1)
#   j3 GPU array  merged 30 h predictions *_toa_calin.nc                       (after j1, parallel with j2)
#   j4 CPU array  UQ analysis, union and true-COT masks (4 configs)           (after j2)
#   j5 CPU array  binned reliability shards, then j6 summarize                (after j2)
#   j7/j8 CPU arr case studies + held-out clouds, single / multi              (after j3)
#   j9 CPU        OOD diagnosis on rescaled bundles                           (after j1)
#   j10 CPU       comparisons, 3-D LOCO, figures, union-vs-in-cloud summary   (after all)
# Re-submitting is safe: finished work is skipped and only failed or missing work reruns. FORCE=1 redoes all.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
mkdir -p logs
N=${NSHARDS:-8}
NX=${N_EXTRA:-6}
F=${FORCE:-0}
E_="ALL,REPO=$REPO,FORCE=$F"
CFGS="config/uq_eval_40m_incloud_single_cal.yaml config/uq_eval_40m_incloud_multi_cal.yaml config/uq_eval_40m_incloud_single_cal_truemask.yaml config/uq_eval_40m_incloud_multi_cal_truemask.yaml"
j0=$(sbatch --parsable --job-name=mimo40_incl_setup --mem=32G --time=01:00:00 --export=$E_,STAGE=setup slurm/incloud_cpu.sbatch)
j1=$(sbatch --parsable --job-name=mimo40_incl_recal --dependency=afterok:$j0 --export=$E_,STAGE=recal slurm/incloud_gpu.sbatch)
j2=$(sbatch --parsable --job-name=mimo40_incl_uq --array=0-1 --dependency=afterok:$j1 --export=$E_,STAGE=uq slurm/incloud_gpu.sbatch)
j3=$(sbatch --parsable --job-name=mimo40_incl_merge --array=0-1 --dependency=afterok:$j1 --export=$E_,STAGE=merge slurm/incloud_gpu.sbatch)
j4=$(sbatch --parsable --job-name=mimo40_incl_ana --array=0-3 --dependency=afterany:$j2 --export=$E_,STAGE=analyze slurm/incloud_cpu.sbatch)
j5=$(sbatch --parsable --job-name=mimo40_incl_bin --array=0-$((N - 1)) --dependency=afterany:$j2 \
     --export=ALL,REPO="$REPO",FORCE=$F,STAGE=bins,NSHARDS=$N,CFGS="$CFGS" slurm/binned_reliability.sbatch)
j6=$(sbatch --parsable --job-name=mimo40_incl_binsum --dependency=afterany:$j5 \
     --export=ALL,REPO="$REPO",STAGE=summarize,CFGS="$CFGS" slurm/binned_reliability.sbatch)
j7=$(sbatch --parsable --job-name=mimo40_incl_case_s --array=0-$NX --dependency=afterany:$j3 \
     --export=$E_,GROUP=single,RELEASE_YAML=config/release_40m_incloud.yaml slurm/release_cases.sbatch)
j8=$(sbatch --parsable --job-name=mimo40_incl_case_m --array=0-$NX --dependency=afterany:$j3 \
     --export=$E_,GROUP=multi,RELEASE_YAML=config/release_40m_incloud.yaml slurm/release_cases.sbatch)
j9=$(sbatch --parsable --job-name=mimo40_incl_ood --mem=64G --dependency=afterok:$j1 --export=$E_,STAGE=ood slurm/incloud_cpu.sbatch)
j10=$(sbatch --parsable --job-name=mimo40_incl_final --mem=32G --time=02:00:00 \
     --dependency=afterany:$j4:$j6:$j7:$j8:$j9 --export=$E_,STAGE=final slurm/incloud_cpu.sbatch)
echo "setup $j0 | recal $j1 | uq $j2 | merge $j3 | analyze $j4 | bins $j5 | binsum $j6 | cases $j7 $j8 | ood $j9 | final $j10"
echo "outputs (emulator/mimo/output/): recalibration_40m_incloud/  uq_eval_40m_incloud/  uq_eval_40m_incloud_truemask/"
echo "  compare_40m_incloud/  release_40m_incloud/  manuscript_40m_incloud/  recalibration_40m_incloud/comparison/RECAL_COMPARISON.md"
