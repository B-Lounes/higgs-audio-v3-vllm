#!/usr/bin/env bash
set -euo pipefail
BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export NODES=1 MAX_PARALLEL=1
exec "$BUNDLE_ROOT/scripts/launch_pool.sh"
