"""Synthesize speech with Microsoft Edge's online TTS and store WAV plus MP3.

The service returns MP3. The MP3 is kept as the original service output.
A WAV copy is written beside it. This script does not store word timings.
The singing pipeline uses tts_with_word_boundaries.py for that.

    python experiments/02_text_to_speech/tts_with_online_service.py --song twinkle_twinkle
"""

import argparse
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import aiohttp
import edge_tts
import sounddevice as sd
import soundfile as sf
from edge_tts.exceptions import EdgeTTSException

from helpers.save_soundfile import save_soundfile
from helpers.song import DEFAULT_VOICE, load_song, output_directory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert text to speech with the online Edge TTS service."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--song",
        help="Folder name under songs/. Lyrics and voice are read from that folder.",
    )
    source.add_argument("--text", help="Text to synthesize, instead of a song folder.")
    source.add_argument(
        "--text-file",
        type=Path,
        help="UTF-8 text file to synthesize, instead of a song folder.",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="Edge TTS voice name. Overrides the voice in the score.",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="Save the audio without playing it.",
    )
    return parser.parse_args()


def resolve_text(args: argparse.Namespace) -> tuple[str, str, str, Path | None]:
    """Return text, source label, voice, and the song output directory."""
    if args.song is not None:
        song = load_song(args.song)
        voice = args.voice or song["voice"]
        return song["lyrics"], str(song["lyrics_path"]), voice, output_directory(song["name"])
    if args.text is not None:
        text = args.text.strip()
        source = "command line"
    else:
        text = _read_text_file(args.text_file)
        source = str(args.text_file)
    if not text:
        raise ValueError("Text must not be empty.")
    return text, source, args.voice or DEFAULT_VOICE, None


def _read_text_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Text file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


async def _collect_mp3(text: str, voice: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice)
    buffer = bytearray()
    async for message in communicate.stream():
        if message["type"] == "audio":
            buffer.extend(message["data"])
    return bytes(buffer)


def synthesize_mp3(text: str, voice: str) -> bytes:
    try:
        mp3_bytes = asyncio.run(_collect_mp3(text, voice))
    except EdgeTTSException as error:
        raise RuntimeError(
            f"The online TTS service failed for voice {voice!r}: {error}"
        ) from error
    except aiohttp.ClientError as error:
        raise RuntimeError(
            "Could not reach the online TTS service. Check the internet connection."
        ) from error

    if not mp3_bytes:
        raise RuntimeError("The online TTS service returned no audio.")
    return mp3_bytes


def main() -> None:
    args = parse_args()
    text, source, voice, output_dir = resolve_text(args)
    print(f"Text source: {source}")
    print(f"Voice: {voice}")

    mp3_bytes = synthesize_mp3(text, voice)
    save_soundfile(mp3_bytes, "speech_preview", audio_format="mp3", directory=output_dir)
    wav_path = save_soundfile(mp3_bytes, "speech_preview", audio_format="wav", directory=output_dir)

    info = sf.info(str(wav_path))
    print(f"Sample rate: {info.samplerate} Hz")
    print(f"Duration: {info.duration:.2f} s")

    if args.no_play:
        return

    audio, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
    print("Playing synthesized speech...")
    sd.play(audio, sample_rate)
    sd.wait()
    print("Done.")


if __name__ == "__main__":
    main()
