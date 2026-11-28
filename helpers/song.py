"""One song is one folder under songs/.

The folder holds everything the pipeline needs to know about that song:

- lyrics.txt: the text sent to TTS
- score.json: bpm, notes, and optional voice and octave

Spoken audio and later phases are written to generated/<name>/.
They are results, not part of the song folder.
"""

import json
import re
from pathlib import Path

from helpers.melody import load_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SONGS_DIR = PROJECT_ROOT / "songs"
GENERATED_DIR = PROJECT_ROOT / "generated"
DEFAULT_VOICE = "en-US-GuyNeural"
_SONG_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def add_song_argument(parser) -> None:
    parser.add_argument(
        "--song",
        required=True,
        help="Folder name under songs/. Example: twinkle_twinkle",
    )


def song_directory(name: str) -> Path:
    folder = SONGS_DIR / _require_name(name)
    if not folder.is_dir():
        known = []
        if SONGS_DIR.is_dir():
            known = sorted(path.name for path in SONGS_DIR.iterdir() if path.is_dir())
        known_text = ", ".join(known) if known else "none"
        raise FileNotFoundError(f"No song folder songs/{name}. Known songs: {known_text}.")
    return folder


def output_directory(name: str) -> Path:
    folder = GENERATED_DIR / _require_name(name)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_song(name: str) -> dict:
    """Lyrics, score, voice, and octave for one song folder."""
    folder = song_directory(name)
    lyrics_path = folder / "lyrics.txt"
    score_path = folder / "score.json"
    if not lyrics_path.is_file():
        raise FileNotFoundError(f"Song {name} needs {lyrics_path}.")
    lyrics = lyrics_path.read_text(encoding="utf-8").strip()
    if not lyrics:
        raise ValueError(f"Lyrics file is empty: {lyrics_path}")

    score = load_score(score_path)
    return {
        "name": _require_name(name),
        "directory": folder,
        "lyrics_path": lyrics_path,
        "score_path": score_path,
        "lyrics": lyrics,
        "score": score,
        "voice": _voice(score, score_path),
        "octave": _octave(score, score_path),
    }


def load_word_timings(name: str) -> tuple[dict, Path]:
    """Word timings written by the TTS phase for this song."""
    path = output_directory(name) / "words.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Word timings not found: {path}. "
            "Run experiments/02_text_to_speech/tts_with_word_boundaries.py "
            f"--song {name} first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    audio_value = payload.get("audio")
    if not audio_value:
        raise ValueError(f"{path} has no audio path.")
    audio_path = Path(audio_value)
    if not audio_path.is_absolute():
        audio_path = PROJECT_ROOT / audio_path
    if not audio_path.is_file():
        raise FileNotFoundError(f"TTS audio not found: {audio_path}")
    return payload, audio_path


def _require_name(name: str) -> str:
    if not isinstance(name, str) or _SONG_NAME.fullmatch(name) is None:
        raise ValueError(
            "A song name must be a folder under songs/, such as 'twinkle_twinkle'."
        )
    return name


def _voice(score: dict, score_path: Path) -> str:
    voice = score.get("voice", DEFAULT_VOICE)
    if not isinstance(voice, str) or not voice.strip():
        raise ValueError(f"{score_path} voice must be an Edge TTS voice name.")
    return voice.strip()


def _octave(score: dict, score_path: Path):
    octave = score.get("octave", "auto")
    if octave == "auto":
        return "auto"
    if isinstance(octave, bool):
        raise ValueError(f"{score_path} octave must be 'auto' or an integer number of semitones.")
    try:
        return int(octave)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{score_path} octave must be 'auto' or an integer number of semitones."
        ) from error
