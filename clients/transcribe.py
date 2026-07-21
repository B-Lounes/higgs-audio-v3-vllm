#!/usr/bin/env python3
"""Send one OpenAI-compatible multipart transcription request."""

from __future__ import annotations

import argparse
import json
import mimetypes
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="Server base URL, e.g. http://node:48000")
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--model", default="higgs-audio-v3-stt")
    parser.add_argument("--language", default="en")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-completion-tokens", type=int, default=1024)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--full-response", action="store_true")
    args = parser.parse_args()

    audio = args.audio.expanduser().resolve()
    if not audio.is_file():
        parser.error(f"audio file does not exist: {audio}")

    data = {
        "model": args.model,
        "language": args.language,
        "temperature": str(args.temperature),
        "max_completion_tokens": str(args.max_completion_tokens),
        "response_format": "json",
    }
    if args.prompt:
        data["prompt"] = args.prompt

    mime = mimetypes.guess_type(audio.name)[0] or "application/octet-stream"
    with audio.open("rb") as handle, httpx.Client(
        timeout=args.timeout,
        trust_env=False,
    ) as client:
        response = client.post(
            f"{args.url.rstrip('/')}/v1/audio/transcriptions",
            data=data,
            files={"file": (audio.name, handle, mime)},
        )
    response.raise_for_status()
    payload = response.json()
    if args.full_response:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(payload["text"])


if __name__ == "__main__":
    main()
