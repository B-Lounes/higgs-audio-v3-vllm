#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=5-00:00:00
#SBATCH --requeue
#SBATCH --signal=TERM@600
set -euo pipefail

BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# shellcheck source=/dev/null
source "$BUNDLE_ROOT/scripts/common.sh"
mkdir -p "$URLS_DIR" "$LOG_DIR"

echo "started_at=$(date -Is) job=$SLURM_JOB_ID array_task=${SLURM_ARRAY_TASK_ID:-0} node=$(hostname -s)"
echo "model=$MODEL_PATH served=$SERVED_MODEL_NAME max_model_len=$MAX_MODEL_LEN"
exec srun --kill-on-bad-exit=1 --cpu-bind=cores --gpu-bind=closest --mem=0 \
  bash "$BUNDLE_ROOT/scripts/serve_one_gpu.sh"
