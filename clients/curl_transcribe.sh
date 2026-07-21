#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
  echo "usage: $0 http://HOST:PORT /absolute/path/to/audio.wav" >&2
  exit 2
fi

curl --noproxy '*' -sS "$1/v1/audio/transcriptions" \
  -F "file=@$2" \
  -F "model=higgs-audio-v3-stt" \
  -F "language=en" \
  -F "temperature=0" \
  -F "max_completion_tokens=1024" \
  -F "response_format=json"
printf '\n'
