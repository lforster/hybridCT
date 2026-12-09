#!/bin/bash
#SBATCH --job-name=mimo40_incl_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
# In-cloud recalibration rerun, CPU steps (normally submitted by slurm/submit_incloud.sh):
#   STAGE=setup                configs (make_incloud_configs.py) + held-out cloud list / per-cloud case configs
#   STAGE=analyze (array 0-3)  run_uq_analysis.py --stage analyze: 0 single_cal, 1 multi_cal (union mask),
#                              2 single_cal_truemask, 3 multi_cal_truemask (true-COT mask) -> T1-T6, F1-F10
#   STAGE=ood                  OOD diagnosis with the bundles rescaled to the in-cloud factors -> R4_*
#   STAGE=final                comparison tables, 3-D LOCO summary, mask comparison, manuscript figures,
#                              union-vs-in-cloud recalibration comparison
# Finished outputs are skipped; FORCE=1 redoes them. Missing inputs are warned about and skipped.
set -uo pipefail                       # no -e: one failed step should not stop the others
REPO=${REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/slurm/env.sh"
cd "$REPO/emulator/mimo"
RY=config/release_40m_incloud.yaml
FF=""
if [ "${FORCE:-0}" = 1 ]; then FF="--force"; fi
echo "[incloud-cpu] STAGE=${STAGE:?set STAGE=setup|analyze|ood|final} task=${SLURM_ARRAY_TASK_ID:-0} FORCE=${FORCE:-0} cwd=$(pwd)"
case "$STAGE" in
  setup)
    python make_incloud_configs.py || exit 1
    python run_release_prep.py -y "$RY" --stage clouds $FF || echo "[WARN] release clouds stage failed" ;;
  analyze)
    CFGS=(config/uq_eval_40m_incloud_single_cal.yaml config/uq_eval_40m_incloud_multi_cal.yaml
          config/uq_eval_40m_incloud_single_cal_truemask.yaml config/uq_eval_40m_incloud_multi_cal_truemask.yaml)
    CFG=${CFGS[${SLURM_ARRAY_TASK_ID:-0}]}
    if [ ! -f "$CFG" ]; then echo "[WARN] $CFG not found; skipped"; exit 0; fi
    OUT=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CFG")
    if [ -f "$OUT/tables/T1_overall.csv" ] && [ "${FORCE:-0}" != 1 ] && [ "$OUT/tables/T1_overall.csv" -nt "$CFG" ]; then
      echo "[skip] $OUT/tables/T1_overall.csv is up to date (FORCE=1 to redo)"; exit 0
    fi
    python run_uq_analysis.py -y "$CFG" --stage analyze ;;
  ood)
    python run_release_prep.py -y "$RY" --stage ood_diagnosis $FF ;;
  final)
    python compare_uq_runs.py -y config/compare_40m_incloud.yaml || echo "[WARN] compare_uq_runs.py failed"
    python run_release_prep.py -y "$RY" --stage calib3d summary $FF || echo "[WARN] calib3d/summary failed"
    python compare_cloud_masks.py --union-root output/uq_eval_40m_incloud --true-root output/uq_eval_40m_incloud_truemask \
        --out output/uq_eval_40m_incloud_truemask/mask_comparison --runs single_cal multi_cal \
        || echo "[WARN] compare_cloud_masks.py failed"
    python make_fig_stratified.py --uq-root output/uq_eval_40m_incloud_truemask --out output/manuscript_40m_incloud \
        || echo "[WARN] make_fig_stratified.py failed"
    python make_fig_binned.py --uq-root output/uq_eval_40m_incloud_truemask --out output/manuscript_40m_incloud \
        || echo "[WARN] make_fig_binned.py failed"
    python make_fig_manuscript_uq.py --uq-root output/uq_eval_40m_incloud_truemask --raw-root output/uq_eval_40m_truemask \
        --compare-dir output/compare_40m_incloud --release-dir output/release_40m_incloud \
        --case-dir ../../reconstruction/results/wc_les_RICO_40m_80kmx80km_T_qc_30.0h/uq_case_study_40m_incloud_single_cal_hullmask \
        --out output/manuscript_40m_incloud || echo "[WARN] make_fig_manuscript_uq.py failed"
    python compare_recalibration.py --out output/recalibration_40m_incloud/comparison \
        || echo "[WARN] compare_recalibration.py failed"
    echo "[incloud-final] outputs: output/manuscript_40m_incloud/, output/recalibration_40m_incloud/comparison/RECAL_COMPARISON.md" ;;
  *) echo "unknown STAGE=$STAGE"; exit 2 ;;
esac
