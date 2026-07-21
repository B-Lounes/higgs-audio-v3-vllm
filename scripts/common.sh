#!/usr/bin/env bash

BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONFIG="${CONFIG:-$BUNDLE_ROOT/configs/higgs-audio-v3-stt.env}"
if [[ "$CONFIG" != /* ]]; then
  CONFIG="$BUNDLE_ROOT/$CONFIG"
fi
if [[ ! -r "$CONFIG" ]]; then
  echo "Configuration is not readable: $CONFIG" >&2
  exit 2
fi

export BUNDLE_ROOT CONFIG
set -a
# shellcheck source=/dev/null
source "$CONFIG"
set +a

die() {
  echo "ERROR: $*" >&2
  exit 2
}
