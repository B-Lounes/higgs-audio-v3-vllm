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
shopt -s nullglob
files=("$URLS_DIR"/*_"$job_id"_*.url)
for file in "${files[@]}"; do
  cat "$file"
done | sort -u
