#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# shellcheck source=/dev/null
source "$BUNDLE_ROOT/scripts/common.sh"

PYTHON="${HF_PYTHON:-python}"
[[ -x "$PYTHON" ]] || die "Hugging Face Python is missing: $PYTHON"

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$MODEL_PATH" "$WHISPER_PROCESSOR_PATH"

"$PYTHON" - "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_PATH" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo, revision, target = sys.argv[1:]
snapshot_download(
    repo_id=repo,
    repo_type="model",
    revision=revision,
    local_dir=target,
    max_workers=96,
)
PY

"$PYTHON" - "$WHISPER_PROCESSOR_REPO" "$WHISPER_PROCESSOR_REVISION" "$WHISPER_PROCESSOR_PATH" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo, revision, target = sys.argv[1:]
snapshot_download(
    repo_id=repo,
    repo_type="model",
    revision=revision,
    local_dir=target,
    allow_patterns=["preprocessor_config.json"],
    max_workers=8,
)
PY

echo "Downloaded $MODEL_REPO@$MODEL_REVISION to $MODEL_PATH"
echo "Downloaded $WHISPER_PROCESSOR_REPO@$WHISPER_PROCESSOR_REVISION feature extractor to $WHISPER_PROCESSOR_PATH"
