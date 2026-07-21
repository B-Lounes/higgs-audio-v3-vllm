#!/usr/bin/env bash
set -euo pipefail
BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# shellcheck source=/dev/null
source "$BUNDLE_ROOT/scripts/common.sh"
job_id="${1:-}"
if [[ -z "$job_id" && -r "$RUNTIME_DIR/last_submission.env" ]]; then
  # shellcheck source=/dev/null
  source "$RUNTIME_DIR/last_submission.env"
  job_id="$JOB_ID"
fi
[[ -n "$job_id" ]] || die "usage: $0 JOB_ID"
squeue -j "$job_id" -o '%.18i %.12P %.28j %.2t %.10M %.6D %R'
sacct -j "$job_id" --format=JobID,State,ExitCode,Elapsed,NodeList -n -P
