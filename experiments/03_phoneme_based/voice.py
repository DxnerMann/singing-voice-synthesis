"""
Keep one buzz running through every voiced sound.

This is the same render as the phoneme pipeline. It reads a timing file
written by assign_timing.py. The pipeline writes that file itself.

    python experiments/03_phoneme_based/voice.py --song hot_cross_buns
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
from singing_synthesis.phoneme_voice import SAMPLE_RATE, render_song


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a continuous voiced source, with filtered voiceless sounds."
    )
    add_song_argument(parser)
    parser.add_argument("--no-play", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    timing = synthesize.load_timing(args.song)
    print(f"Song: {timing.get('song', args.song)}")
    print(f"{'word':<12} {'phone':<6} {'note':<6} frequency  sound")
    audio = render_song(timing, SAMPLE_RATE)
    save_soundfile(audio, "03_05_voice", SAMPLE_RATE, directory=output_directory(args.song))
    if args.no_play:
        return
    print("Playing voice...")
    sd.play(audio, SAMPLE_RATE)
    sd.wait()
    print("Done.")


if __name__ == "__main__":
    main()
