"""Sing one song folder.

    python -m singing_synthesis --song hot_cross_buns
"""

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
_ROOT = _SRC.parent
for _path in (_SRC, _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from singing_synthesis import synthesize


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sing the lyric and score in a songs/ folder."
    )
    parser.add_argument("--song", required=True, help="Folder name under songs/.")
    parser.add_argument(
        "--octave",
        default=None,
        help="Override the octave in the score. 'auto' or semitones.",
    )
    parser.add_argument("--play", action="store_true", help="Play the sung file.")
    args = parser.parse_args()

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
