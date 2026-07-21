# Higgs Audio v3 on vLLM

Small out-of-tree vLLM bridge for `bosonai/higgs-audio-v3-stt`
(built and validated on AMD MI210 GPUs).

The checkpoint has a Whisper frontend, a temporal projector and a Qwen3 text
decoder, but vLLM has no implementation for the complete `HiggsAudio3Model`
architecture. This repo contains the missing glue: audio preprocessing, the
encoder and projector, audio-token insertion, checkpoint mapping, and the
OpenAI-style transcription endpoint.

## Layout

```text
bridge/     vLLM plugin and model implementation
clients/    small transcription clients
scripts/    install, download, launch and lifecycle helpers
slurm/      one-node launcher (one replica per GPU)
configs/    example configuration
docs/       short validation note
```

The model files, audio, logs and cluster-specific settings are intentionally
not part of the repository.

## Setup

Install a ROCm/PyTorch/vLLM environment that matches the target machine. Then:

```bash
python -m pip install -r requirements-runtime.txt
cp configs/higgs-audio-v3-stt.env.example configs/higgs-audio-v3-stt.env
${EDITOR:-vi} configs/higgs-audio-v3-stt.env

./scripts/download_weights.sh
./scripts/install_bridge.sh
./scripts/check.sh
```

Set `VLLM_VENV_DIR` (or `VENV_DIR`) in the config. The download helper fetches
the pinned public Higgs checkpoint and Whisper processor into `weights/`.

## Serving

The Slurm profile starts one BF16 vLLM process per GPU on a node:

```bash
./scripts/launch_smoke.sh
./scripts/launch_one_node.sh
./scripts/health_check.sh JOB_ID
```

Send a request with:

```bash
./clients/transcribe.py \
  --url http://HOST:PORT \
  --audio /path/to/audio.wav
```

The endpoint is `POST /v1/audio/transcriptions`. Audio is resampled to 16 kHz,
processed in four-second chunks, and decoded greedily by Qwen3.

## Validation

The bridge was checked against the pinned Transformers path on two LibriSpeech
clips. Generated token suffixes and final text matched, and the same outputs
were returned through the HTTP endpoint. The deployment profile was also
brought up as eight independent BF16 replicas on MI210 GPUs. See
[`docs/validation.md`](docs/validation.md) for the short record.

Author: B-Lounes <lounesbenali.2@gmail.com>
