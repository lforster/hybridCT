#!/bin/bash
#SBATCH --job-name=mimo40_incl_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH -G 1
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
# In-cloud recalibration rerun, GPU steps (normally submitted by slurm/submit_incloud.sh):
#   STAGE=recal                 recalibrate.py on in-cloud pixels -> <model_dir>/calibration_incloud.json
#   STAGE=uq    (array 0-1)     run_uq_analysis.py --stage predict, single_cal / multi_cal (new caches)
#   STAGE=merge (array 0-1)     calibrated merged 30 h predictions, tag _MIMO_{single,multi}_40m_toa_calin
# Finished work is skipped (existing in-cloud calibration with the same fit set, valid caches,
# up-to-date merged files). FORCE=1 redoes it. Missing configs are warned about and skipped.
set -euo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/slurm/env.sh"
cd "$REPO/emulator/mimo"
python make_incloud_configs.py
TASK=${SLURM_ARRAY_TASK_ID:-0}
NETS=(single multi)
NET=${NETS[$TASK]}
echo "[incloud-gpu] STAGE=${STAGE:?set STAGE=recal|uq|merge} task=$TASK FORCE=${FORCE:-0} cwd=$(pwd)"
case "$STAGE" in
  recal)
    if [ ! -f config/recalibration_40m_incloud.yaml ]; then echo "[WARN] no in-cloud recalibration config; skipped"; exit 0; fi
    if [ "${FORCE:-0}" = 1 ]; then
      python recalibrate.py -y config/recalibration_40m_incloud.yaml
    else
      python recalibrate.py -y config/recalibration_40m_incloud.yaml --skip-existing
    fi ;;
  uq)
    CFG="config/uq_eval_40m_incloud_${NET}_cal.yaml"
    if [ ! -f "$CFG" ]; then echo "[WARN] $CFG not found; skipped"; exit 0; fi
    if [ "${FORCE:-0}" = 1 ]; then
      python run_uq_analysis.py -y "$CFG" --stage predict --overwrite
    else
      python run_uq_analysis.py -y "$CFG" --stage predict
    fi ;;
  merge)
    if [ "$NET" = single ]; then
      CFGS=()
      for t in n705 n60 n456 n261 nadir 261 456 60 705; do
        c="config/deployed_40m_incloud/config_${t}_mimo_evaluate.yaml"
        if [ -f "$c" ]; then CFGS+=("$c"); else echo "[WARN] $c not found; left out of the merge"; fi
      done
    else
      CFGS=()
      c="config/deployed_40m_incloud/config_multiangle_mimo_evaluate.yaml"
      if [ -f "$c" ]; then CFGS+=("$c"); else echo "[WARN] $c not found"; fi
    fi
    if [ ${#CFGS[@]} -eq 0 ]; then echo "[WARN] no configs for the $NET merge; skipped"; exit 0; fi
    SK="--skip-complete"
    if [ "${FORCE:-0}" = 1 ]; then SK=""; fi
    python evaluate_and_merge_mimo.py --time 30.0 --resolution 40 --configs "${CFGS[@]}" \
        --apply-calibration --tag "_MIMO_${NET}_40m_toa_calin" $SK ;;
  *) echo "unknown STAGE=$STAGE"; exit 2 ;;
esac
