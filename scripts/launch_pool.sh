#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# shellcheck source=/dev/null
source "$BUNDLE_ROOT/scripts/common.sh"
mkdir -p "$LOG_DIR" "$URLS_DIR" "$RUNTIME_DIR"

(( NODES >= 1 )) || die "NODES must be at least 1"
(( MAX_PARALLEL >= 1 )) || die "MAX_PARALLEL must be at least 1"
array_spec="0-$((NODES - 1))%$MAX_PARALLEL"

sbatch_args=(
  --parsable
  --job-name="$JOB_NAME"
  --partition="$PARTITION"
  --array="$array_spec"
  --nodes=1
  --ntasks-per-node="$TASKS_PER_NODE"
  --gpus-per-node="$GPUS_PER_NODE"
  --cpus-per-task="$CPUS_PER_TASK"
  --mem=0
  --time="$TIME_LIMIT"
  --output="$LOG_DIR/%x-%A_%a.out"
  --error="$LOG_DIR/%x-%A_%a.err"
  --export="ALL,BUNDLE_ROOT=$BUNDLE_ROOT,CONFIG=$CONFIG"
)
if [[ -n "$QOS" ]]; then
  sbatch_args+=(--qos="$QOS")
fi
if [[ -n "$EXCLUDE_NODES" ]]; then
  sbatch_args+=(--exclude="$EXCLUDE_NODES")
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' sbatch "${sbatch_args[@]}" "$BUNDLE_ROOT/slurm/serve_higgs_node.sbatch"
  printf '\n'
  exit 0
fi

job_id="$(sbatch "${sbatch_args[@]}" "$BUNDLE_ROOT/slurm/serve_higgs_node.sbatch")"
job_id="${job_id%%;*}"
{
  printf 'JOB_ID=%q\n' "$job_id"
  printf 'CONFIG=%q\n' "$CONFIG"
  printf 'SUBMITTED_AT=%q\n' "$(date -Is)"
  printf 'NODES=%q\n' "$NODES"
} > "$RUNTIME_DIR/last_submission.env"

echo "job_id=$job_id nodes=$NODES expected_endpoints=$((NODES * GPUS_PER_NODE))"
echo "status: $BUNDLE_ROOT/scripts/status.sh $job_id"
echo "urls:   $BUNDLE_ROOT/scripts/collect_urls.sh $job_id"
echo "stop:   $BUNDLE_ROOT/scripts/stop.sh $job_id"
