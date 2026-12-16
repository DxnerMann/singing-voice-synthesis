"""Phonemes and note timings for the phoneme pipeline.

espeak splits each score word. Those phonemes are placed on the score
syllables, and each one receives a note and a duration. No audio is written.
"""

from phonemizer.backend import EspeakBackend
from phonemizer.separator import Separator

from helpers.melody import note_length_to_seconds, note_to_frequency

PHONE_SEPARATOR = Separator(phone=" ", syllable="", word="")
CONSONANT_SECONDS = 0.05
VOWEL_MARKS = set("aeiouæɑɐɒɔɘəɚɛɜɝɞɨɪɯɵɶøʊʉʌʏɤœ")
SYLLABIC_MARKS = ("̩", "̍")
NON_ONSET = "ŋ"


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
    for word in sung_words(song["score"]["notes"]):
        phones = phonemes_for(backend, word["text"])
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
