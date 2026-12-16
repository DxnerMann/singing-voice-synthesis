"""
Shape each vowel with formants so it has a color, not only a pitch.

The timing still comes from assign_timing.py. Consonants stay short noise.
This listening step uses the resonators from src. The phoneme pipeline goes
one step further and keeps the buzz through voiced consonants.

    python experiments/03_phoneme_based/formants.py --song hot_cross_buns
"""

import argparse
import sys
from pathlib import Path

import sounddevice as sd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHONEME_DIR = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "src"
for folder in (SRC, PROJECT_ROOT, PHONEME_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import synthesize
from helpers.save_soundfile import save_soundfile
from helpers.song import add_song_argument, output_directory
from singing_synthesis.formant import SAMPLE_RATE, render_song


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthesize vowels with formants and consonants as noise."
    )
    add_song_argument(parser)
    parser.add_argument("--no-play", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    timing = synthesize.load_timing(args.song)
    print(f"Song: {timing.get('song', args.song)}")
    print(f"{'word':<12} {'vowel':<6} {'note':<6} frequency  formants")
    audio = render_song(timing, SAMPLE_RATE)
    save_soundfile(
        audio,
        "03_04_formant",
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
