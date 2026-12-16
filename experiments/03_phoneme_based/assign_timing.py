"""
Give each phoneme the note and duration of its score syllable.

No audio is written. This is the second step of the phoneme method. The
phoneme pipeline in src uses the same timing.

    python experiments/03_phoneme_based/assign_timing.py --song hot_cross_buns
"""

import argparse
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
    CONSONANT_SECONDS,
    espeak_language,
    open_backend,
    time_song,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assign each phoneme a score note and a duration. Writes no audio."
    )
    add_song_argument(parser)
    parser.add_argument(
        "--consonant-seconds",
        type=float,
        default=CONSONANT_SECONDS,
        help="Duration of one consonant, in seconds. The vowel keeps the rest of the note.",
    )
    return parser.parse_args()


def render_table(words: list[dict]) -> None:
    print(f"{'word':<12} {'syllable':<10} {'note':<6} {'sec':>6}  phonemes")
    for word in words:
        for index, syllable in enumerate(word["syllables"]):
            pieces = [
                f"{item['phoneme']}:{item['seconds']:.2f}"
                for item in syllable["phonemes"]
            ]
            label = word["text"] if index == 0 else ""
            flag = ""
            if index == 0 and word["split"] != "vowels":
                flag = f"  ({word['split']})"
            print(
                f"{label:<12} {syllable['syllable']:<10} {syllable['note']:<6} "
                f"{syllable['seconds']:>6.2f}  {' '.join(pieces)}{flag}"
            )


def main() -> None:
    args = parse_args()
    if args.consonant_seconds <= 0:
        raise SystemExit("--consonant-seconds must be greater than 0.")
    song = load_song(args.song)
    requested = espeak_language(song)
    backend, language = open_backend(requested)
    timed = time_song(song, backend, args.consonant_seconds)

    print(f"Song: {song['name']}")
    print(f"Language: {language}")
    if language != requested:
        print(f"Requested language {requested} was not available.")
    print(f"Consonant duration: {args.consonant_seconds:.2f} s")
    render_table(timed["words"])

    report = {
        "song": song["name"],
        "language": language,
        "bpm": timed["bpm"],
        "consonant_seconds": args.consonant_seconds,
        "seconds": timed["seconds"],
        "words": timed["words"],
    }
    path = output_directory(song["name"]) / "03_02_phoneme_timing.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Duration: {timed['seconds']:.2f} s")
    print(f"Saved timing: {path}")


if __name__ == "__main__":
    main()
