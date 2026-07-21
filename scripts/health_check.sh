#!/usr/bin/env bash
set -euo pipefail
BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# shellcheck source=/dev/null
source "$BUNDLE_ROOT/scripts/common.sh"
job_id="${1:-}"
mapfile -t urls < <("$BUNDLE_ROOT/scripts/collect_urls.sh" "$job_id")
(( ${#urls[@]} > 0 )) || die "No registered endpoints for job ${job_id:-last submission}"
failed=0
for url in "${urls[@]}"; do
  if payload="$(curl --noproxy '*' -fsS "$url/v1/models")"; then
    model="$(jq -r '.data[0].id // empty' <<<"$payload")"
    printf 'ok\t%s\t%s\n' "$url" "$model"
  else
    printf 'fail\t%s\n' "$url" >&2
    failed=1
  fi
done
exit "$failed"
