"""
Run the speech-based pipeline in src for one song folder.

    python experiments/02_speech_based/sing.py --song twinkle_twinkle

The sung file is generated/<name>/02_03_sung.wav.
The separate phase scripts in this folder still run one step at a time.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "src"
for path in (SRC, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from helpers.song import add_song_argument
from singing_synthesis import synthesize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the singing pipeline for one song.")
    add_song_argument(parser)
    parser.add_argument(
        "--octave",
        default=None,
        help="Override the score octave for this run.",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Play the sung file after the last phase.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wav_path = synthesize(args.song, octave=args.octave)
    print(f"Sung audio: {wav_path}")
    if not args.play:
        return

    import sounddevice as sd
    import soundfile as sf

    audio, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
    print("Playing...")
    sd.play(audio, sample_rate)
    sd.wait()
    print("Done.")


if __name__ == "__main__":
    main()
