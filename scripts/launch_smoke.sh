#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# shellcheck source=/dev/null
source "$BUNDLE_ROOT/scripts/common.sh"
mkdir -p "$LOG_DIR" "$URLS_DIR" "$RUNTIME_DIR"

sbatch_args=(
  --parsable
  --job-name="${SMOKE_JOB_NAME:-higgs-v3-smoke}"
  --partition="$PARTITION"
  --nodes=1 --ntasks-per-node=1 --gpus-per-node=1 --cpus-per-task=16 --mem=0
  --time="${SMOKE_TIME_LIMIT:-02:00:00}"
  --output="$LOG_DIR/%x-%j.out" --error="$LOG_DIR/%x-%j.err"
  --export="ALL,BUNDLE_ROOT=$BUNDLE_ROOT,CONFIG=$CONFIG"
  "$BUNDLE_ROOT/slurm/serve_higgs_node.sbatch"
)
if [[ -n "$QOS" ]]; then
  sbatch_args+=(--qos="$QOS")
fi
job_id="$(sbatch "${sbatch_args[@]}")"
job_id="${job_id%%;*}"
echo "smoke_job_id=$job_id"
echo "status: $BUNDLE_ROOT/scripts/status.sh $job_id"
echo "stop:   $BUNDLE_ROOT/scripts/stop.sh $job_id"
