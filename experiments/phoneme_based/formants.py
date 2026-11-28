"""
Shape each vowel with formants so it has a color, not only a pitch.

The timing still comes from assign_timing.py. A vowel is no longer a sine.
It is a buzz at the note frequency, passed through three resonators at the
vowel's formant frequencies. A diphthong glides from one set of formants to
the next. Consonants stay short noise.

Frequencies are average adult male values, in the Peterson and Barney range.
Any IPA vowel espeak is likely to emit has an entry. An unknown vowel falls
back to schwa.

    python experiments/phoneme_based/formants.py --song hot_cross_buns
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHONEME_DIR = Path(__file__).resolve().parent
for folder in (PROJECT_ROOT, PHONEME_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import synthesize
from helpers.save_soundfile import save_soundfile
from helpers.song import add_song_argument, output_directory

SAMPLE_RATE = synthesize.SAMPLE_RATE
VOWEL_AMPLITUDE = synthesize.VOWEL_AMPLITUDE
BANDWIDTHS = (90.0, 110.0, 170.0)
VOWEL_FADE_SECONDS = 0.01
# Length marks, stress, and other modifiers that do not change the vowel target.
DIACRITICS = set("ːˑˈˌ˞̩̰̤̥̹̜̟̠̘̙̝̞̍̃̈̽˔˕ʲʷˠ")

# F1, F2, F3 in Hz. One target is a steady vowel.
VOWELS = {
    "i": (270.0, 2290.0, 3010.0),
    "y": (270.0, 2000.0, 2800.0),
    "ɨ": (300.0, 1600.0, 2300.0),
    "ʉ": (300.0, 1400.0, 2200.0),
    "ɯ": (300.0, 900.0, 2200.0),
    "u": (300.0, 870.0, 2240.0),
    "ɪ": (390.0, 1990.0, 2550.0),
    "ʏ": (360.0, 1800.0, 2500.0),
    "ʊ": (440.0, 1020.0, 2240.0),
    "e": (480.0, 2000.0, 2650.0),
    "ø": (450.0, 1600.0, 2400.0),
    "ɘ": (450.0, 1500.0, 2500.0),
    "ɵ": (450.0, 1100.0, 2400.0),
    "ɤ": (450.0, 900.0, 2400.0),
    "o": (450.0, 800.0, 2400.0),
    "ə": (500.0, 1500.0, 2500.0),
    "ɚ": (490.0, 1350.0, 1690.0),
    "ɝ": (490.0, 1350.0, 1690.0),
    "ɛ": (530.0, 1840.0, 2480.0),
    "œ": (550.0, 1600.0, 2400.0),
    "ɜ": (500.0, 1400.0, 2500.0),
    "ɞ": (550.0, 1100.0, 2400.0),
    "ʌ": (640.0, 1190.0, 2390.0),
    "ɔ": (570.0, 840.0, 2410.0),
    "æ": (660.0, 1720.0, 2410.0),
    "ɐ": (600.0, 1400.0, 2500.0),
    "a": (800.0, 1400.0, 2500.0),
    "ɶ": (700.0, 1500.0, 2400.0),
    "ɑ": (730.0, 1090.0, 2440.0),
    "ɒ": (650.0, 950.0, 2400.0),
}

# A diphthong moves from the first target to the second across the note.
DIPHTHONGS = {
    "eɪ": ((480.0, 2000.0, 2650.0), (330.0, 2300.0, 2900.0)),
    "aɪ": ((730.0, 1090.0, 2440.0), (390.0, 1990.0, 2550.0)),
    "aʊ": ((730.0, 1090.0, 2440.0), (440.0, 1020.0, 2240.0)),
    "oʊ": ((450.0, 800.0, 2400.0), (300.0, 870.0, 2240.0)),
    "əʊ": ((500.0, 1400.0, 2500.0), (300.0, 870.0, 2240.0)),
    "ɔɪ": ((570.0, 840.0, 2410.0), (390.0, 1990.0, 2550.0)),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthesize vowels with formants and consonants as noise."
    )
    add_song_argument(parser)
    parser.add_argument("--no-play", action="store_true")
    return parser.parse_args()


def vowel_targets(phone: str) -> tuple[tuple[float, float, float], tuple[float, float, float], bool]:
    """Return the start formants, the end formants, and whether the vowel was known."""
    r_colored = any(character in phone for character in "ɹ˞ɚɝ")
    body = "".join(
        character
        for character in phone
        if character not in DIACRITICS and character not in "ɹl˞"
    )
    known = True
    if body in DIPHTHONGS:
        start, end = DIPHTHONGS[body]
    elif body in VOWELS:
        start = end = VOWELS[body]
    else:
        matched = None
        for size in range(len(body), 0, -1):
            piece = body[:size]
            if piece in DIPHTHONGS:
                matched = DIPHTHONGS[piece]
                break
            if piece in VOWELS:
                target = VOWELS[piece]
                matched = (target, target)
                break
        if matched is None:
            target = VOWELS["ə"]
            start = end = target
            known = False
        else:
            start, end = matched
    if r_colored and body not in {"ɚ", "ɝ"}:
        start = (start[0], start[1], 1700.0)
        end = (end[0], end[1], 1700.0)
    return start, end, known


def formant_track(start, end, count: int) -> np.ndarray:
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    if count <= 1 or np.allclose(start, end):
        return np.repeat(start.reshape(1, 3), count, axis=0)
    weight = np.linspace(0.0, 1.0, count, dtype=np.float64).reshape(count, 1)
    return (1.0 - weight) * start + weight * end


def glottal_source(count: int, frequency: float, sample_rate: int) -> np.ndarray:
    """One buzz cycle per pitch period.

    The folds close in a small fraction of the cycle. That keeps energy up
    near the higher formants, so a front vowel does not collapse into the
    fundamental.
    """
    phase = (np.arange(count, dtype=np.float64) * (frequency / sample_rate)) % 1.0
    open_at = 0.35
    close_at = 0.40
    flow = np.zeros(count, dtype=np.float64)
    opening = phase < open_at
    closing = (phase >= open_at) & (phase < close_at)
    flow[opening] = 0.5 * (1.0 - np.cos(np.pi * phase[opening] / open_at))
    closing_phase = (phase[closing] - open_at) / (close_at - open_at)
    flow[closing] = np.cos(0.5 * np.pi * closing_phase)
    derivative = np.diff(flow, prepend=flow[0])
    derivative -= np.mean(derivative)
    peak = np.max(np.abs(derivative))
    if peak > 0:
        derivative /= peak
    return derivative


def resonate(
    source: np.ndarray,
    frequencies: np.ndarray,
    sample_rate: int,
    bandwidths: np.ndarray | None = None,
) -> np.ndarray:
    """Cascade F1, F2, and F3. Each resonator has unity gain at 0 Hz.

    ``bandwidths`` may be three values, or one bandwidth triple per sample.
    """
    audio = np.array(source, dtype=np.float64, copy=True)
    limit = sample_rate * 0.45
    if bandwidths is None:
        bands = np.tile(np.asarray(BANDWIDTHS, dtype=np.float64), (audio.size, 1))
    else:
        bands = np.asarray(bandwidths, dtype=np.float64)
        if bands.shape == (3,):
            bands = np.tile(bands, (audio.size, 1))
    for index in range(3):
        freq = np.clip(frequencies[:, index], 50.0, limit)
        radius = np.exp(-np.pi * bands[:, index] / sample_rate)
        cosine = np.cos(2.0 * np.pi * freq / sample_rate)
        coefficient_1 = 2.0 * radius * cosine
        coefficient_2 = -(radius * radius)
        input_gain = 1.0 - coefficient_1 - coefficient_2
        previous = 0.0
        before = 0.0
        for sample in range(audio.size):
            current = (
                input_gain[sample] * audio[sample]
                + coefficient_1[sample] * previous
                + coefficient_2[sample] * before
            )
            audio[sample] = current
            before = previous
            previous = current
    return audio


def fade(audio: np.ndarray, sample_rate: int, seconds: float) -> np.ndarray:
    fade_len = min(int(sample_rate * seconds), audio.size // 2)
    if fade_len <= 0:
        return audio
    slope = np.linspace(0.0, 1.0, fade_len)
    audio[:fade_len] *= slope
    audio[-fade_len:] *= slope[::-1]
    return audio


def scale_to_peak(audio: np.ndarray, target: float) -> np.ndarray:
    margin = min(audio.size // 10, 400)
    body = audio[margin:] if audio.size - margin > 16 else audio
    peak = float(np.max(np.abs(body))) if body.size else 0.0
    if peak < 1e-8:
        return audio
    return audio * (target / peak)


def render_vowel(phone: dict, frequency: float, sample_rate: int) -> tuple[np.ndarray, str]:
    count = int(round(float(phone["seconds"]) * sample_rate))
    if count <= 0:
        return np.zeros(0, dtype=np.float64), ""
    start, end, known = vowel_targets(phone["phoneme"])
    track = formant_track(start, end, count)
    source = glottal_source(count, frequency, sample_rate)
    audio = resonate(source, track, sample_rate)
    if not np.isfinite(audio).all():
        raise RuntimeError(f"Formant filter became unstable on {phone['phoneme']!r}.")
    audio = scale_to_peak(audio, VOWEL_AMPLITUDE)
    audio = fade(audio, sample_rate, VOWEL_FADE_SECONDS)
    label = _formant_label(start, end)
    if not known:
        label += "  (schwa)"
    return audio, label


def render_consonant(seconds: float, sample_rate: int, noise) -> np.ndarray:
    count = int(round(seconds * sample_rate))
    if count <= 0:
        return np.zeros(0, dtype=np.float64)
    burst = noise.uniform(-1.0, 1.0, count) * synthesize.CONSONANT_AMPLITUDE
    return synthesize.fade(burst, sample_rate)


def _formant_label(start, end) -> str:
    if start == end:
        return f"F1 {start[0]:.0f}  F2 {start[1]:.0f}  F3 {start[2]:.0f}"
    return (
        f"F1 {start[0]:.0f}→{end[0]:.0f}  "
        f"F2 {start[1]:.0f}→{end[1]:.0f}  "
        f"F3 {start[2]:.0f}→{end[2]:.0f}"
    )


def render_song(timing: dict, sample_rate: int) -> np.ndarray:
    noise = np.random.default_rng(0)
    pieces = []
    for word in timing["words"]:
        for syllable in word["syllables"]:
            frequency = float(syllable["frequency"])
            vowel_label = ""
            for phone in syllable["phonemes"]:
                if phone["kind"] == "vowel":
                    audio, vowel_label = render_vowel(phone, frequency, sample_rate)
                else:
                    audio = render_consonant(float(phone["seconds"]), sample_rate, noise)
                pieces.append(audio)
            print(
                f"{word['text']:<12} {phone_symbol(syllable):<6} {syllable['note']:<6} "
                f"{frequency:>7.2f} Hz  {vowel_label}"
            )
    if not pieces:
        raise ValueError("The timing list has no phonemes to render.")
    return np.concatenate(pieces)


def phone_symbol(syllable: dict) -> str:
    vowels = [item["phoneme"] for item in syllable["phonemes"] if item["kind"] == "vowel"]
    return " ".join(vowels) if vowels else "-"


def main() -> None:
    args = parse_args()
    timing = synthesize.load_timing(args.song)
    print(f"Song: {timing.get('song', args.song)}")
    print(f"{'word':<12} {'vowel':<6} {'note':<6} frequency  formants")
    audio = render_song(timing, SAMPLE_RATE)
    save_soundfile(
        audio,
        "formant",
        SAMPLE_RATE,
        directory=output_directory(args.song),
    )
    if args.no_play:
        return
    print("Playing formant melody...")
    sd.play(audio, SAMPLE_RATE)
    sd.wait()
    print("Done.")


if __name__ == "__main__":
    main()
