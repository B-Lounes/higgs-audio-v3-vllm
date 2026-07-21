#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# shellcheck source=/dev/null
source "$BUNDLE_ROOT/scripts/common.sh"

[[ -s "$MODEL_PATH/config.json" ]] || die "Missing model snapshot: $MODEL_PATH"
[[ -s "$MODEL_PATH/model-00001-of-00002.safetensors" ]] || die "Missing first weight shard"
[[ -s "$MODEL_PATH/model-00002-of-00002.safetensors" ]] || die "Missing second weight shard"
[[ -s "$WHISPER_PROCESSOR_PATH/preprocessor_config.json" ]] || die "Missing Whisper feature extractor"
[[ -x "$VENV_DIR/bin/vllm" ]] || die "Missing vLLM CLI: $VENV_DIR/bin/vllm"
[[ -d "$BUNDLE_ROOT/bridge" ]] || die "Missing native vLLM bridge directory"

model_sha="$(sha256sum "$MODEL_PATH/model-00001-of-00002.safetensors" | awk '{print $1}')"
[[ "$model_sha" == "ee2160c035cef428edd4a0dca35fef31cb49531776677f0b597c0fc859599580" ]] || \
  die "First model shard checksum mismatch"
model_sha="$(sha256sum "$MODEL_PATH/model-00002-of-00002.safetensors" | awk '{print $1}')"
[[ "$model_sha" == "ad37c68f8dd3f97d32027b54b1ba7f10428ac2dcd0e675ee7bcafd3ef68ba7c3" ]] || \
  die "Second model shard checksum mismatch"

export VLLM_PLUGINS="$PLUGIN_NAME"
export HIGGS_AUDIO_WHISPER_PROCESSOR="$WHISPER_PROCESSOR_PATH"
export PYTHONPATH="$BUNDLE_ROOT/bridge${PYTHONPATH:+:$PYTHONPATH}"
"$VENV_DIR/bin/python" - <<PY
import pickle
from transformers import AutoConfig
from vllm.plugins import load_general_plugins
from vllm.model_executor.models.registry import ModelRegistry
load_general_plugins()
assert "$MODEL_ARCH" in ModelRegistry.get_supported_archs()
config = AutoConfig.from_pretrained(
    "$MODEL_PATH", trust_remote_code=False, local_files_only=True
)
assert type(config).__module__ == "higgs_audio3_vllm.configuration"
assert pickle.loads(pickle.dumps(config)).chunk_size_seconds == 4.0
import httpx, soundfile
PY

echo "ok: $MODEL_REPO@$MODEL_REVISION"
echo "ok: $MODEL_ARCH registered by vLLM plugin $PLUGIN_NAME"
echo "ok: importable local config loads without trust_remote_code and pickles"
echo "ok: partition=$PARTITION qos=$QOS endpoints_per_node=$GPUS_PER_NODE"
