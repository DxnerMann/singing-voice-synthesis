"""Score helpers for the Twinkle, Twinkle test piece."""

import json
import re
from pathlib import Path

NOTE_OFFSETS = {
    "C": 0, "C#": 1, "Db": 1,
    "D": 2, "D#": 3, "Eb": 3,
    "E": 4,
    "F": 5, "F#": 6, "Gb": 6,
    "G": 7, "G#": 8, "Ab": 8,
    "A": 9, "A#": 10, "Bb": 10,
    "B": 11,
}


def note_to_frequency(note_name: str) -> float:
    """Frequency in Hz. A4 is 440 Hz, and one octave doubles the frequency."""
    match = re.match(r"^([A-Ga-g][#b]?)(-?\d+)$", note_name.strip())
    if not match:
        raise ValueError(
            f"Invalid note format: {note_name!r}. Use a format like 'A4', 'C#5', or 'Bb3'."
        )

    note, octave = match.groups()
    semitone_from_c = NOTE_OFFSETS[note.capitalize()]
    semitones_from_c0 = int(octave) * 12 + semitone_from_c
    semitones_from_a4 = semitones_from_c0 - (4 * 12 + 9)
    return 440.0 * (2.0 ** (semitones_from_a4 / 12.0))


def note_length_to_seconds(note_length: float, bpm: float) -> float:
    """Convert a length where 1.0 is a whole note into seconds.

    One beat is a quarter note, so a whole note lasts four beats.
    """
    seconds_per_beat = 60.0 / bpm
    return note_length * seconds_per_beat * 4.0


def load_score(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Score not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    notes = payload.get("notes")
    if not isinstance(notes, list) or not notes:
        raise ValueError(f"{path} needs a non-empty 'notes' list.")
    if "bpm" not in payload:
        raise ValueError(f"{path} needs a 'bpm' value.")
    return payload


def musical_words(score: dict) -> list[dict]:
    """One entry per word: text, note, and duration in seconds.

    Every syllable of a word must name the same note. Twinkle's first two
    lines are written that way, so a word can be sung on a single pitch.
    """
    bpm = float(score["bpm"])
    words = []
    for item in score["notes"]:
        text = str(item["word"])
        note = str(item["note"])
        seconds = note_length_to_seconds(float(item["length"]), bpm)
        if seconds <= 0:
            raise ValueError(f"Note length must be positive, got {item['length']!r}.")
        if words and words[-1]["text"] == text:
            if words[-1]["note"] != note:
                raise ValueError(
                    f"Word {text!r} spans more than one pitch "
                    f"({words[-1]['note']}, {note})."
                )
            words[-1]["seconds"] += seconds
            continue
        words.append({"text": text, "note": note, "seconds": seconds})
    return words


def normalize_word(text: str) -> str:
    return "".join(character for character in text.lower() if character.isalpha())


def pair_spoken_words(spoken: list[dict], musical: list[dict]) -> list[dict]:
    """Match TTS words to score words in order.

    Punctuation-only boundaries from the TTS service are ignored. The
    remaining words must be the same text in the same order as the score.
    """
    spoken_words = [word for word in spoken if normalize_word(str(word["text"]))]
    if len(spoken_words) != len(musical):
        raise ValueError(
            "The TTS word list and the score do not line up.\n"
            f"TTS:   {[word['text'] for word in spoken_words]}\n"
            f"Score: {[word['text'] for word in musical]}"
        )

    pairs = []
    for said, sung in zip(spoken_words, musical):
        said_text = normalize_word(str(said["text"]))
        score_text = normalize_word(sung["text"])
        if said_text != score_text:
            raise ValueError(
                f"Word mismatch: TTS has {said['text']!r}, the score has {sung['text']!r}."
            )
        pairs.append(
            {
                "text": sung["text"],
                "note": sung["note"],
                "seconds": float(sung["seconds"]),
                "source_start": float(said["start"]),
                "source_end": float(said["end"]),
            }
        )
    return pairs
