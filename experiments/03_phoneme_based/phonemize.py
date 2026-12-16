"""
List the phonemes of each score word next to its syllables.

No audio is written. This is the first step of the phoneme method. The
phoneme pipeline in src does the same split and then continues to audio.

    python experiments/03_phoneme_based/phonemize.py --song hot_cross_buns
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "src"
for folder in (SRC, PROJECT_ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from helpers.song import add_song_argument, load_song, output_directory
from singing_synthesis.phoneme_analysis import (
    espeak_language,
    open_backend,
    phonemes_for,
    sung_words,
)


def note_text(notes: list[str]) -> str:
    if all(note == notes[0] for note in notes):
        return notes[0]
    return " ".join(notes)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Show espeak phonemes for each word in a song score."
    )
    add_song_argument(parser)
    args = parser.parse_args()

    song = load_song(args.song)
    words = sung_words(song["score"]["notes"])
    requested = espeak_language(song)
    backend, language = open_backend(requested)

    print(f"Song: {song['name']}")
    print(f"Language: {language}")
    if language != requested:
        print(f"Requested language {requested} was not available.")
    print(f"{'word':<12} {'notes':<12} {'syllables':<18} phonemes")

    rows = []
    for word in words:
        phones = phonemes_for(backend, word["text"])
        syllables = " ".join(word["syllables"])
        notes = note_text(word["notes"])
        print(f"{word['text']:<12} {notes:<12} {syllables:<18} {' '.join(phones)}")
        rows.append(
            {
                "text": word["text"],
                "syllables": word["syllables"],
                "notes": word["notes"],
                "lengths": word["lengths"],
                "phonemes": phones,
            }
        )

    report = {
        "song": song["name"],
        "language": language,
        "words": rows,
    }
    path = output_directory(song["name"]) / "03_01_phonemes.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved phonemes: {path}")


if __name__ == "__main__":
    main()
