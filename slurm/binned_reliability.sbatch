#!/bin/bash
#SBATCH --job-name=mimo40_binrel
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
# Binned error-uncertainty reliability from the existing UQ caches (CPU only, no inference).
#   array task i runs shard i/N of the (config, dataset, angle) list; STAGE=summarize merges.
#   TRUEMASK=1 uses the *_truemask.yaml configs (see slurm/submit_truemask.sh).
#   Finished parts are skipped, so resubmitting reruns only missing or failed tasks. FORCE=1 redoes all.
set -euo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/slurm/env.sh"
cd "$REPO/emulator/mimo"
CFGS=${CFGS:-"config/uq_eval_40m_single_cal.yaml config/uq_eval_40m_multi_cal.yaml config/uq_eval_40m_single_raw.yaml config/uq_eval_40m_multi_raw.yaml"}
if [ "${TRUEMASK:-0}" = 1 ]; then          # true-COT mask: configs generated from the base ones (idempotent)
  python make_truemask_configs.py
  CFGS="config/uq_eval_40m_single_cal_truemask.yaml config/uq_eval_40m_multi_cal_truemask.yaml config/uq_eval_40m_single_raw_truemask.yaml config/uq_eval_40m_multi_raw_truemask.yaml"
fi
F=""
if [ "${FORCE:-0}" = 1 ]; then F="--overwrite"; fi   # (a bare `F=$([ ... ] && ...)` exits under set -e when FORCE=0)
echo "[binned] TRUEMASK=${TRUEMASK:-0} STAGE=${STAGE:-bins} shard=${SLURM_ARRAY_TASK_ID:-0}/${NSHARDS:-1} FORCE=${FORCE:-0} cwd=$(pwd)"
if [ "${STAGE:-bins}" = summarize ]; then
  python run_uq_binned_reliability.py -y $CFGS --stage summarize
else
  python run_uq_binned_reliability.py -y $CFGS --stage bins --shard "${SLURM_ARRAY_TASK_ID:-0}/${NSHARDS:-1}" \
      --workers "${SLURM_CPUS_PER_TASK:-4}" $F
fi
