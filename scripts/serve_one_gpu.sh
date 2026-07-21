#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# shellcheck source=/dev/null
source "$BUNDLE_ROOT/scripts/common.sh"
[[ -r "$VENV_DIR/bin/activate" ]] || die "Missing vLLM environment: $VENV_DIR"
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

global_rank="${SLURM_PROCID:?SLURM_PROCID is required}"
local_rank="${SLURM_LOCALID:?SLURM_LOCALID is required}"
host_name="${SLURMD_NODENAME:-$(hostname -s)}"
job_id="${SLURM_JOB_ID:?SLURM_JOB_ID is required}"
array_job_id="${SLURM_ARRAY_JOB_ID:-$job_id}"
array_task_id="${SLURM_ARRAY_TASK_ID:-0}"

visible_gpu="${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}}"
if [[ -n "$visible_gpu" && "$visible_gpu" != *,* ]]; then
  gpu_id=0
else
  gpu_id="$local_rank"
fi
export HIP_VISIBLE_DEVICES="$gpu_id"
export CUDA_VISIBLE_DEVICES="$gpu_id"

if [[ "$job_id" =~ ^[0-9]+$ ]]; then
  job_port_offset="$(( (10#$job_id % 40) * 256 ))"
else
  job_port_offset=0
fi
port="$((PORT_BASE + job_port_offset + local_rank))"
internal_port="$((INTERNAL_PORT_BASE + job_port_offset + local_rank * INTERNAL_PORT_STRIDE))"
master_port="$((MASTER_PORT_BASE + job_port_offset + local_rank))"
export VLLM_PORT="$internal_port"

runtime_base="${SLURM_TMPDIR:-/tmp/${USER:-user}}"
runtime_dir="$runtime_base/higgs-audio-v3-stt-$job_id/r$local_rank"
export TMPDIR="$runtime_dir/tmp"
export MIOPEN_USER_DB_PATH="$runtime_dir/miopen_user_db"
export MIOPEN_CUSTOM_CACHE_DIR="$runtime_dir/miopen_cache"
export HIP_CACHE_PATH="$runtime_dir/hip_cache"
export XDG_CACHE_HOME="$runtime_dir/xdg_cache"
export XDG_CONFIG_HOME="$runtime_dir/xdg_config"
export TRITON_CACHE_DIR="$runtime_dir/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="$runtime_dir/torchinductor_cache"
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" \
  "$HIP_CACHE_PATH" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" \
  "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$URLS_DIR" "$LOG_DIR"

export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx90a}"
export ROCM_HOME="${ROCM_HOME:-/opt/rocm}"
export PATH="$ROCM_HOME/bin:$ROCM_HOME/lib/llvm/bin:$PATH"
export PYTHONPATH="$BUNDLE_ROOT/bridge${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY="127.0.0.1,localhost,::1,$host_name${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1
export VLLM_DO_NOT_TRACK=1
export DO_NOT_TRACK=1
export VLLM_PLUGINS="$PLUGIN_NAME"
export HIGGS_AUDIO_WHISPER_PROCESSOR="$WHISPER_PROCESSOR_PATH"
export HIGGS_AUDIO_ENCODER_BATCH_SIZE

# Stable defaults for this ROCm vLLM build.
export VLLM_ROCM_USE_AITER="${VLLM_ROCM_USE_AITER:-0}"
export VLLM_ROCM_USE_AITER_LINEAR="${VLLM_ROCM_USE_AITER_LINEAR:-0}"
export VLLM_ROCM_USE_AITER_RMSNORM="${VLLM_ROCM_USE_AITER_RMSNORM:-0}"
export VLLM_ROCM_USE_AITER_MOE="${VLLM_ROCM_USE_AITER_MOE:-0}"
export VLLM_ROCM_USE_AITER_MHA="${VLLM_ROCM_USE_AITER_MHA:-0}"
export VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION="${VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION:-0}"
export VLLM_ROCM_USE_AITER_TRITON_GEMM="${VLLM_ROCM_USE_AITER_TRITON_GEMM:-0}"
export VLLM_ROCM_USE_SKINNY_GEMM="${VLLM_ROCM_USE_SKINNY_GEMM:-0}"

python - <<PY
from vllm.plugins import load_general_plugins
from vllm.model_executor.models.registry import ModelRegistry
load_general_plugins()
assert "$MODEL_ARCH" in ModelRegistry.get_supported_archs(), ModelRegistry.get_supported_archs()
PY

url_file="$URLS_DIR/${host_name}_${array_job_id}_${array_task_id}_${local_rank}.url"
tmp_url_file="${url_file}.tmp"
server_log="$LOG_DIR/server_${array_job_id}_${array_task_id}_${host_name}_gpu${local_rank}.log"
server_pid=""
cleanup() {
  rm -f "$url_file" "$tmp_url_file"
  if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "$SERVER_STARTUP_STAGGER_SECONDS" != 0 ]]; then
  sleep "$((local_rank * SERVER_STARTUP_STAGGER_SECONDS))"
fi

args=(
  "$MODEL_PATH"
  --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0
  --port "$port"
  --dtype "$DTYPE"
  --model-impl vllm
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT"
  --allowed-local-media-path "$ALLOWED_LOCAL_MEDIA_PATH"
  --master-port "$master_port"
)
if [[ "$ENFORCE_EAGER" == 1 ]]; then
  args+=(--enforce-eager)
fi
if [[ -n "$EXTRA_VLLM_ARGS" ]]; then
  # shellcheck disable=SC2206
  extra_args=($EXTRA_VLLM_ARGS)
  args+=("${extra_args[@]}")
fi

{
  echo "started_at=$(date -Is)"
  echo "job_id=$job_id array_job_id=$array_job_id array_task_id=$array_task_id"
  echo "host=$host_name global_rank=$global_rank local_rank=$local_rank visible_gpu=$visible_gpu gpu_id=$gpu_id"
  echo "model=$MODEL_PATH revision=$MODEL_REVISION served_model=$SERVED_MODEL_NAME arch=$MODEL_ARCH"
  echo "port=$port internal_port=$internal_port master_port=$master_port"
  printf 'server_args='
  printf '%q ' vllm serve "${args[@]}"
  printf '\n'
} >> "$server_log"

vllm serve "${args[@]}" >> "$server_log" 2>&1 &
server_pid=$!
deadline="$((SECONDS + SERVER_HEALTH_TIMEOUT_SEC))"
ready=0
while (( SECONDS < deadline )); do
  if curl --noproxy '*' -fsS "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
    ready=1
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    status=0
    wait "$server_pid" || status=$?
    echo "server died before readiness with status=$status; log=$server_log" >&2
    tail -n 200 "$server_log" >&2 || true
    (( status != 0 )) || status=1
    exit "$status"
  fi
  sleep "$HEALTH_POLL_SECONDS"
done
[[ "$ready" == 1 ]] || {
  echo "readiness timeout after ${SERVER_HEALTH_TIMEOUT_SEC}s; log=$server_log" >&2
  tail -n 200 "$server_log" >&2 || true
  exit 1
}

printf 'http://%s:%s\n' "$host_name" "$port" > "$tmp_url_file"
mv "$tmp_url_file" "$url_file"
echo "registered=$url_file endpoint=http://$host_name:$port ready_at=$(date -Is)" >> "$server_log"
wait "$server_pid"
