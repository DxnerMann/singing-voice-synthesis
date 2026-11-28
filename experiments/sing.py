"""
Speak a song, fit the rhythm, then shift the pitch.

Lyrics, score, voice, and octave come from songs/<name>/.

    python experiments/sing.py --song twinkle_twinkle

The sung file is generated/<name>/sung.wav.
The rhythm-only file is generated/<name>/rhythm.wav.
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from helpers.song import add_song_argument

PYTHON = sys.executable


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


def run(script: Path, *args: str) -> None:
    command = [PYTHON, str(script), *args]
    print()
    print(">", " ".join(command))
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def main() -> None:
    args = parse_args()
    experiments = PROJECT_ROOT / "experiments"
    run(
        experiments / "02_text_to_speech" / "tts_with_word_boundaries.py",
        "--song",
        args.song,
        "--no-play",
    )
    run(experiments / "03_match_rhythm" / "match_rhythm.py", "--song", args.song)
    pitch_args = ["--song", args.song]
    if args.octave is not None:
        pitch_args.extend(["--octave", args.octave])
    if args.play:
        pitch_args.append("--play")
    run(experiments / "04_shift_pitch" / "shift_pitch.py", *pitch_args)
    print()
    print(f"Sung audio: {PROJECT_ROOT / 'generated' / args.song / 'sung.wav'}")


if __name__ == "__main__":
    main()
