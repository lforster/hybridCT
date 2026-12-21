#!/bin/bash
#SBATCH --job-name=mimo40_divtrain
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --signal=SIGUSR1@120
#SBATCH --requeue
#SBATCH --output=logs/%x_%A_%a.out

#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH -G 1


# One diversity-loss retraining per array task (plan from make_diversity_variants.py --stage setup):
#   sbatch --array=0-9 slurm/diversity_train.sbatch
# Near the time limit Lightning saves hpc_ckpt_*.ckpt and requeues; the rerun resumes. Finished runs and
# task ids beyond the plan exit 0, so resubmitting the array is safe. FORCE=1 retrains.
set -euo pipefail
source "${REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$REPO/emulator/mimo"
srun python make_diversity_variants.py -y config/diversity_40m.yaml --stage train --exec \
    --task "$SLURM_ARRAY_TASK_ID" $([ "${FORCE:-0}" = 1 ] && echo --force)
