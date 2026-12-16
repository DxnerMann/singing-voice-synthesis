"""Phoneme-based singing: one song folder in, one WAV out.

The lyric is split into phonemes, each phoneme is given the note and duration
of its syllable, and the waveform is synthesized. Voiced sounds are a glottal
buzz shaped by formants. Voiceless sounds are filtered noise.
"""

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from helpers.save_soundfile import save_soundfile
from helpers.song import load_song, output_directory

from singing_synthesis.phoneme_analysis import (
    espeak_language,
    open_backend,
    phonemes_for,
    sung_words,
    time_song,
)
from singing_synthesis.phoneme_voice import SAMPLE_RATE, render_song


def synthesize(song_name: str, consonant_seconds: float = 0.05) -> Path:
    """Sing ``songs/<song_name>/`` from phonemes and return the WAV path."""
    if consonant_seconds <= 0:
        raise ValueError("consonant_seconds must be greater than 0.")
    song = load_song(song_name)
    directory = output_directory(song["name"])
    requested = espeak_language(song)
    backend, language = open_backend(requested)

    print(f"Song: {song['name']}")
    print(f"Language: {language}")
    if language != requested:
        print(f"Requested language {requested} was not available.")

    rows = []
    for word in sung_words(song["score"]["notes"]):
        phones = phonemes_for(backend, word["text"])
        rows.append(
            {
                "text": word["text"],
                "syllables": word["syllables"],
                "notes": word["notes"],
                "lengths": word["lengths"],
                "phonemes": phones,
            }
        )
    phoneme_path = directory / "03_01_phonemes.json"
    phoneme_path.write_text(
        json.dumps(
            {"song": song["name"], "language": language, "words": rows},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved phonemes: {phoneme_path}")

    timed = time_song(song, backend, consonant_seconds)
    timing = {
        "song": song["name"],
        "language": language,
        "bpm": timed["bpm"],
        "consonant_seconds": consonant_seconds,
        "seconds": timed["seconds"],
        "words": timed["words"],
    }
    timing_path = directory / "03_02_phoneme_timing.json"
    timing_path.write_text(
        json.dumps(timing, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved timing: {timing_path}")
    print(f"{'word':<12} {'phone':<6} {'note':<6} frequency  sound")
    audio = render_song(timing, SAMPLE_RATE)
    wav_path = save_soundfile(audio, "03_05_voice", SAMPLE_RATE, directory=directory)
    return wav_path
