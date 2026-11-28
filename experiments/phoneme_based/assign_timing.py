"""
Give each phoneme the note and duration of its score syllable.

No audio is written. Phonemes come from espeak, one score word at a time,
the same way as phonemize.py. The language comes from the score, or from the
voice name when the score does not set one.

Each vowel is the nucleus of one syllable. A single consonant between vowels
starts the next syllable. In a longer cluster the first consonant stays with
the previous syllable and the rest start the next one. ŋ always stays, because
it cannot start an English syllable. When espeak finds a different number of
vowels than the score has syllables, extra vowels share a note and a missing
vowel is held across the extra notes.

Inside a syllable every consonant gets a short fixed duration. The vowel keeps
the rest of the note. On a very short note the consonants shrink so the vowel
still receives half of the note.

    python experiments/phoneme_based/assign_timing.py --song hot_cross_buns
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHONEME_DIR = Path(__file__).resolve().parent
for folder in (PROJECT_ROOT, PHONEME_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import phonemize
from helpers.melody import note_length_to_seconds, note_to_frequency
from helpers.song import add_song_argument, load_song, output_directory

CONSONANT_SECONDS = 0.05
VOWEL_MARKS = set("aeiouæɑɐɒɔɘəɚɛɜɝɞɨɪɯɵɶøʊʉʌʏɤœ")
# A syllable-bearing consonant uses this mark, as in n̩.
SYLLABIC_MARKS = ("̩", "̍")
# ŋ is a legal English coda and never a legal onset.
NON_ONSET = "ŋ"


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


def is_vowel(phone: str) -> bool:
    """A vowel or diphthong is one nucleus. eɪ counts once because it is one phone."""
    if any(mark in phone for mark in SYLLABIC_MARKS):
        return True
    return any(character in VOWEL_MARKS for character in phone)


def split_cluster(cluster: list[int], phones: list[str]) -> tuple[list[int], list[int]]:
    """Split consonants between two vowels into a coda and the next onset."""
    coda = []
    rest = list(cluster)
    while rest and NON_ONSET in phones[rest[0]]:
        coda.append(rest.pop(0))
    if not rest:
        return coda, []
    if len(rest) == 1:
        return coda, rest
    coda.append(rest.pop(0))
    return coda, rest


def even_groups(phones: list[str], syllable_count: int) -> list[list[str]]:
    """Used when a word has no vowel phone. Extra notes repeat the last phone."""
    if syllable_count <= len(phones):
        groups = []
        start = 0
        for index in range(syllable_count):
            remaining = syllable_count - index
            take = (len(phones) - start) // remaining
            groups.append(phones[start:start + take])
            start += take
        return groups

    groups = [[phone] for phone in phones]
    while len(groups) < syllable_count:
        groups.append([phones[-1]])
    return groups


def vowel_groups(phones: list[str], syllable_count: int) -> tuple[list[list[str]], str]:
    """Place phones onto exactly as many groups as the score has syllables."""
    nuclei = [index for index, phone in enumerate(phones) if is_vowel(phone)]
    if not nuclei:
        return even_groups(phones, syllable_count), "even"

    groups = [[index] for index in nuclei]
    method = "vowels"
    while len(groups) > syllable_count:
        method = "merged"
        gap_at = min(
            range(len(groups) - 1),
            key=lambda index: groups[index + 1][0] - groups[index][-1],
        )
        groups[gap_at] = groups[gap_at] + groups[gap_at + 1]
        del groups[gap_at + 1]
    while len(groups) < syllable_count:
        method = "melisma"
        groups.append([groups[-1][-1]])

    primary = {}
    for group_index, vowel_indexes in enumerate(groups):
        for vowel_index in vowel_indexes:
            primary.setdefault(vowel_index, group_index)

    owned: list[list[int]] = [[] for _ in groups]
    first_vowel = nuclei[0]
    last_vowel = nuclei[-1]
    for index, phone in enumerate(phones):
        if is_vowel(phone):
            owned[primary[index]].append(index)
            continue
        if index < first_vowel:
            owned[primary[first_vowel]].append(index)
            continue
        if index > last_vowel:
            owned[-1].append(index)
            continue
        previous = max(vowel for vowel in nuclei if vowel < index)
        following = min(vowel for vowel in nuclei if vowel > index)
        cluster = list(range(previous + 1, following))
        coda, onset = split_cluster(cluster, phones)
        target = previous if index in coda else following
        owned[primary[target]].append(index)

    placed = []
    for group_index, vowel_indexes in enumerate(groups):
        indexes = list(owned[group_index])
        for vowel_index in vowel_indexes:
            if vowel_index not in indexes:
                indexes.append(vowel_index)
        if not indexes:
            raise RuntimeError("A score syllable received no phonemes.")
        placed.append([phones[index] for index in sorted(indexes)])
    return placed, method


def phoneme_durations(phones: list[str], total_seconds: float, consonant_seconds: float) -> list[float]:
    """Consonants take a short slice. Vowels share whatever time is left."""
    vowel_at = [index for index, phone in enumerate(phones) if is_vowel(phone)]
    consonant_count = len(phones) - len(vowel_at)
    if not vowel_at:
        each = total_seconds / len(phones)
        durations = [each] * len(phones)
        target = len(phones) - 1
    else:
        consonant_budget = consonant_seconds * consonant_count
        vowel_room = total_seconds - consonant_budget
        minimum_vowel_room = total_seconds * 0.5
        if vowel_room < minimum_vowel_room:
            vowel_room = minimum_vowel_room
            each_consonant = (total_seconds - vowel_room) / consonant_count
        else:
            each_consonant = consonant_seconds
        each_vowel = vowel_room / len(vowel_at)
        durations = [
            each_vowel if is_vowel(phone) else each_consonant
            for phone in phones
        ]
        target = vowel_at[-1]
    durations[target] += total_seconds - sum(durations)
    rounded = [round(value, 6) for value in durations]
    rounded[target] = round(rounded[target] + (total_seconds - sum(rounded)), 6)
    return rounded


def time_song(song: dict, backend, consonant_seconds: float) -> dict:
    bpm = float(song["score"]["bpm"])
    words = []
    cursor = 0.0
    for word in phonemize.sung_words(song["score"]["notes"]):
        phones = phonemize.phonemes_for(backend, word["text"])
        if not phones:
            raise ValueError(f"espeak returned no phonemes for {word['text']!r}.")
        groups, method = vowel_groups(phones, len(word["syllables"]))
        if len(groups) != len(word["syllables"]):
            raise RuntimeError(
                f"Could not place {word['text']!r} onto {len(word['syllables'])} syllables."
            )
        syllables = []
        for syllable, note, length, group in zip(
            word["syllables"], word["notes"], word["lengths"], groups
        ):
            seconds = note_length_to_seconds(float(length), bpm)
            if seconds <= 0:
                raise ValueError(f"Note length must be positive, got {length!r}.")
            durations = phoneme_durations(group, seconds, consonant_seconds)
            timed = []
            for phone, duration in zip(group, durations):
                timed.append(
                    {
                        "phoneme": phone,
                        "kind": "vowel" if is_vowel(phone) else "consonant",
                        "seconds": duration,
                        "start": round(cursor, 6),
                    }
                )
                cursor += duration
            syllables.append(
                {
                    "syllable": syllable,
                    "note": note,
                    "frequency": round(note_to_frequency(note), 2),
                    "seconds": round(seconds, 6),
                    "start": timed[0]["start"],
                    "phonemes": timed,
                }
            )
        words.append(
            {
                "text": word["text"],
                "split": method,
                "phonemes": phones,
                "syllables": syllables,
            }
        )
    return {"bpm": bpm, "seconds": round(cursor, 6), "words": words}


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
    requested = phonemize.espeak_language(song)
    backend, language = phonemize.open_backend(requested)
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
    path = output_directory(song["name"]) / "phoneme_timing.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Duration: {timed['seconds']:.2f} s")
    print(f"Saved timing: {path}")


if __name__ == "__main__":
    main()
