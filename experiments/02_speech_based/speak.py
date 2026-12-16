"""
Synthesize speech and save one timing entry per word.

Pass the song folder. Lyrics and voice come from songs/<name>/. Audio and
word timings are written to generated/<name>/.

    python experiments/02_speech_based/speak.py --song twinkle_twinkle

Offsets from the service are in 100-nanosecond ticks. Divide by 10_000_000
to get seconds. The rhythm and pitch phases use this word list. It is not a
phoneme alignment.
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "src"
for path in (SRC, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import sounddevice as sd
import soundfile as sf

from helpers.save_soundfile import save_soundfile
from helpers.song import DEFAULT_VOICE, PROJECT_ROOT as REPO_ROOT, load_song, output_directory
from singing_synthesis.speech import speak


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Online TTS that also stores word start and end times."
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
    else:
        text = _read_text_file(args.text_file)
    if not text:
        raise ValueError("Text must not be empty.")
    source = "command line" if args.text is not None else str(args.text_file)
    return text, source, args.voice or DEFAULT_VOICE, None


def _read_text_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Text file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Text file is empty: {path}")
    return text


def save_words(path: Path, voice: str, audio_path: Path, words: list[dict], duration: float, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "voice": voice,
        "audio": str(audio_path.relative_to(REPO_ROOT)),
        "sample_rate": sample_rate,
        "duration": round(duration, 4),
        "words": words,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved word timings: {path}")
    print(f"Words: {len(words)}")


def main() -> None:
    args = parse_args()
    text, source, voice, output_dir = resolve_text(args)
    print(f"Text source: {source}")
    print(f"Voice: {voice}")

    mp3_bytes, words = speak(text, voice)
    save_soundfile(mp3_bytes, "02_01_speech", audio_format="mp3", directory=output_dir)
    wav_path = save_soundfile(mp3_bytes, "02_01_speech", audio_format="wav", directory=output_dir)

    info = sf.info(str(wav_path))
    print(f"Sample rate: {info.samplerate} Hz")
    print(f"Duration: {info.duration:.2f} s")
    words_path = wav_path.with_name("02_01_words.json")
    save_words(words_path, voice, wav_path, words, info.duration, info.samplerate)

    last_end = words[-1]["end"]
    if last_end > info.duration + 0.05:
        print(
            f"Warning: last word ends at {last_end:.3f} s, "
            f"after the WAV duration of {info.duration:.3f} s."
        )

    if args.no_play:
        return

    audio, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
    print("Playing synthesized speech...")
    sd.play(audio, sample_rate)
    sd.wait()
    print("Done.")


if __name__ == "__main__":
    main()
