"""Audio playback example: ask the backend to speak some text, save it and play it.

Requires the backend to be running (``uvicorn app.main:app``). The script never sees an
API key; it only talks to the backend.

Usage::

    python -m scripts.tts_demo "नमस्ते! आपका order कल शाम तक पहुँच जाएगा।"
    python -m scripts.tts_demo "Yaar, kal meeting kitne baje hai?" --voice p938jm67mr
    python -m scripts.tts_demo "Hello there" --format wav --speed 1.2 --no-play
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def play(path: Path) -> None:
    """Open the file in the system's default audio player."""
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606  (local file we just wrote)
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    else:
        subprocess.run(["xdg-open", str(path)], check=False)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text")
    parser.add_argument("--language", default="auto", help="hi | en | hinglish | auto")
    parser.add_argument("--voice", help="voice id (see GET /api/v1/tts/voices)")
    parser.add_argument("--format", default="mp3", choices=["mp3", "wav", "ogg", "opus"])
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--backend", default=os.getenv("BACKEND_URL", "http://localhost:8000"))
    parser.add_argument("--out", default=str(ROOT / "data" / "tts_demo"))
    parser.add_argument("--no-play", action="store_true")
    args = parser.parse_args()

    body = {"text": args.text, "language": args.language, "output_format": args.format, "speed": args.speed}
    if args.voice:
        body["voice_id"] = args.voice

    started = time.perf_counter()
    with httpx.Client(base_url=args.backend, timeout=120) as client:
        response = client.post("/api/v1/tts", json=body)
        if response.is_error:
            print(f"Error {response.status_code}: {response.json().get('error', response.text)}", file=sys.stderr)
            return 1
        meta = response.json()
        audio = client.get(meta["audio_url"])  # temporary URL, expires after ~15 minutes
        audio.raise_for_status()
    elapsed_ms = (time.perf_counter() - started) * 1000

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{meta['audio_id']}.{meta['format']}"
    path.write_bytes(audio.content)

    voice = meta["voice"]
    print(f"Language : {meta['language']['code']} ({meta['language']['source']})")
    print(f"Voice    : {voice.get('name')} [{voice.get('id')}] via {voice['source']}")
    if voice.get("accent_note"):
        print(f"Note     : {voice['accent_note']}")
    print(f"Audio    : {meta['format']}, {meta['size_bytes']} bytes, {meta['chars_billed']} chars billed")
    print(f"Latency  : Pāṇini {meta['latency']['api_ms']:.0f} ms, end-to-end {elapsed_ms:.0f} ms")
    print(f"Saved to : {path}")
    if not args.no_play:
        play(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
