"""
List the phonemes of each score word next to its syllables.

No audio is written. The lyric in the score is split with espeak, one word
at a time, in score order. The language comes from score.json when a song
sets "language". Otherwise it is taken from the voice name, so en-US-GuyNeural
uses en-us.

    python experiments/phoneme_based/phonemize.py --song hot_cross_buns
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phonemizer.backend import EspeakBackend
from phonemizer.separator import Separator

from helpers.song import add_song_argument, load_song, output_directory

PHONE_SEPARATOR = Separator(phone=" ", syllable="", word="")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show espeak phonemes for each word in a song score."
    )
    add_song_argument(parser)
    return parser.parse_args()


def sung_words(notes: list[dict]) -> list[dict]:
    """One row per sung word, keeping every syllable and note."""
    words = []
    for item in notes:
        text = str(item["word"])
        syllable = str(item["syllable"])
        note = str(item["note"])
        length = float(item["length"])
        if words and words[-1]["text"] == text:
            words[-1]["syllables"].append(syllable)
            words[-1]["notes"].append(note)
            words[-1]["lengths"].append(length)
            continue
        words.append(
            {
                "text": text,
                "syllables": [syllable],
                "notes": [note],
                "lengths": [length],
            }
        )
    return words


def espeak_language(song: dict) -> str:
    """Language code for espeak, from the score or the voice name."""
    language = song["score"].get("language")
    if isinstance(language, str) and language.strip():
        return language.strip()
    parts = song["voice"].split("-")
    if len(parts) >= 2 and len(parts[0]) == 2 and len(parts[1]) == 2 and parts[1].isalpha():
        return f"{parts[0].lower()}-{parts[1].lower()}"
    return "en-us"


def open_backend(language: str) -> tuple[EspeakBackend, str]:
    candidates = [language]
    short = language.split("-", 1)[0]
    if short and short not in candidates:
        candidates.append(short)
    errors = []
    for candidate in candidates:
        try:
            backend = EspeakBackend(
                candidate,
                preserve_punctuation=False,
                with_stress=False,
            )
            return backend, candidate
        except RuntimeError as error:
            errors.append(f"{candidate}: {error}")
    raise RuntimeError(
        "espeak could not load a language for this song.\n" + "\n".join(errors)
    )


def phonemes_for(backend: EspeakBackend, word: str) -> list[str]:
    spoken = backend.phonemize([word], separator=PHONE_SEPARATOR, strip=True)[0]
    return [phone for phone in spoken.split() if phone]


def note_text(notes: list[str]) -> str:
    if all(note == notes[0] for note in notes):
        return notes[0]
    return " ".join(notes)


def main() -> None:
    args = parse_args()
    song = load_song(args.song)
    words = sung_words(song["score"]["notes"])
    requested = espeak_language(song)
    backend, language = open_backend(requested)

    print(f"Song: {song['name']}")
    print(f"Language: {language}")
    if language != requested:
        print(f"Requested language {requested} was not available.")
    print(
        f"{'word':<12} {'notes':<12} {'syllables':<18} phonemes"
    )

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
    path = output_directory(song["name"]) / "phonemes.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved phonemes: {path}")


if __name__ == "__main__":
    main()
