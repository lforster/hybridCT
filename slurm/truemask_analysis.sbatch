#!/bin/bash
#SBATCH --job-name=mimo40_tmask_uq
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
# True-COT-mask rerun of run_uq_analysis.py --stage analyze (T1-T6, F1-F10) from the existing caches.
#   array task i -> config i of single_cal, multi_cal, single_raw, multi_raw (CPU only, no inference).
#   A config whose tables/T1_overall.csv exists is skipped, so resubmitting reruns only missing or
#   failed configs. FORCE=1 redoes all. Missing caches are warned about and skipped by the analysis.
set -euo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/slurm/env.sh"
cd "$REPO/emulator/mimo"
python make_truemask_configs.py
TAGS=(single_cal multi_cal single_raw multi_raw)
TAG=${TAGS[${SLURM_ARRAY_TASK_ID:-0}]}
CFG="config/uq_eval_40m_${TAG}_truemask.yaml"
OUT="output/uq_eval_40m_truemask/${TAG}"
echo "[truemask] TAG=$TAG CFG=$CFG FORCE=${FORCE:-0} cwd=$(pwd)"
if [ ! -f "$CFG" ]; then
  echo "[WARN] $CFG not found (base config missing?); skipped"
  exit 0
fi
if [ -f "$OUT/tables/T1_overall.csv" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "[skip] $OUT/tables/T1_overall.csv exists (FORCE=1 to redo)"
  exit 0
fi
python run_uq_analysis.py -y "$CFG" --stage analyze
