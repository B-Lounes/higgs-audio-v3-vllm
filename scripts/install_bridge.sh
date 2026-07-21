#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# shellcheck source=/dev/null
source "$BUNDLE_ROOT/scripts/common.sh"

[[ -x "$VENV_DIR/bin/python" ]] || die "Missing vLLM environment: $VENV_DIR"
[[ -f "$BUNDLE_ROOT/bridge/pyproject.toml" ]] || \
  die "Missing bridge package: $BUNDLE_ROOT/bridge/pyproject.toml"

"$VENV_DIR/bin/python" -m pip install \
  --requirement "$BUNDLE_ROOT/requirements-runtime.txt"

"$VENV_DIR/bin/python" -m pip install \
  --no-build-isolation \
  --no-deps \
  --force-reinstall \
  "$BUNDLE_ROOT/bridge"

VLLM_PLUGINS="$PLUGIN_NAME" \
HIGGS_AUDIO_WHISPER_PROCESSOR="$WHISPER_PROCESSOR_PATH" \
"$VENV_DIR/bin/python" - <<PY
from importlib.metadata import entry_points

entries = {
    entry.name: entry.value
    for entry in entry_points(group="vllm.general_plugins")
}
assert entries.get("$PLUGIN_NAME") == \
    "higgs_audio3_vllm.plugin:register", entries
print(f"installed $PLUGIN_NAME={entries['$PLUGIN_NAME']}")
PY
