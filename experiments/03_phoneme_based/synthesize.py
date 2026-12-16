"""
Render a phoneme timing list as a simple sung tone.

Vowels become a sine wave at the note frequency stored in the timing file.
Consonants become a short burst of noise. The timing comes from
assign_timing.py, so any song under songs/ can be rendered the same way.

    python experiments/03_phoneme_based/synthesize.py --song hot_cross_buns
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from helpers.save_soundfile import save_soundfile
from helpers.song import add_song_argument, output_directory

SAMPLE_RATE = 44100
VOWEL_AMPLITUDE = 0.35
CONSONANT_AMPLITUDE = 0.12
FADE_SECONDS = 0.005


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthesize vowels as tones and consonants as noise."
    )
    add_song_argument(parser)
    parser.add_argument("--no-play", action="store_true")
    return parser.parse_args()


def load_timing(name: str) -> dict:
    path = output_directory(name) / "03_02_phoneme_timing.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Phoneme timing not found: {path}. "
            "Run experiments/03_phoneme_based/assign_timing.py "
            f"--song {name} first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    words = payload.get("words")
    if not isinstance(words, list) or not words:
        raise ValueError(f"{path} has no timed words.")
    return payload


def fade(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Short edges keep a phoneme boundary from clicking."""
    fade_len = min(int(sample_rate * FADE_SECONDS), audio.size // 2)
    if fade_len <= 0:
        return audio
    slope = np.linspace(0.0, 1.0, fade_len)
    audio[:fade_len] *= slope
    audio[-fade_len:] *= slope[::-1]
    return audio


def render_phoneme(phone: dict, frequency: float, sample_rate: int, noise) -> np.ndarray:
    count = int(round(float(phone["seconds"]) * sample_rate))
    if count <= 0:
        return np.zeros(0, dtype=np.float64)
    if phone["kind"] == "vowel":
        time = np.arange(count, dtype=np.float64) / sample_rate
        audio = np.sin(2.0 * np.pi * frequency * time) * VOWEL_AMPLITUDE
    else:
        audio = noise.uniform(-1.0, 1.0, count) * CONSONANT_AMPLITUDE
    return fade(audio, sample_rate)


def render_song(timing: dict, sample_rate: int) -> np.ndarray:
    noise = np.random.default_rng(0)
    pieces = []
    for word in timing["words"]:
        for syllable in word["syllables"]:
            frequency = float(syllable["frequency"])
            vowel_seconds = 0.0
            for phone in syllable["phonemes"]:
                if phone["kind"] == "vowel":
                    vowel_seconds += float(phone["seconds"])
                pieces.append(render_phoneme(phone, frequency, sample_rate, noise))
            print(
                f"{word['text']:<12} {syllable['syllable']:<10} {syllable['note']:<6} "
                f"{frequency:>7.2f} Hz  vowel {vowel_seconds:.2f}s"
            )
    if not pieces:
        raise ValueError("The timing list has no phonemes to render.")
    return np.concatenate(pieces)


def main() -> None:
    args = parse_args()
    timing = load_timing(args.song)
    print(f"Song: {timing.get('song', args.song)}")
    print(f"{'word':<12} {'syllable':<10} {'note':<6} frequency  vowel")
    audio = render_song(timing, SAMPLE_RATE)
    save_soundfile(
        audio,
        "03_03_phoneme",
        SAMPLE_RATE,
        directory=output_directory(args.song),
    )
    if args.no_play:
        return
    print("Playing phoneme melody...")
    sd.play(audio, SAMPLE_RATE)
    sd.wait()
    print("Done.")


if __name__ == "__main__":
    main()
