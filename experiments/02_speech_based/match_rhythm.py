"""
Fit each spoken word to the length in the score.

The pitch stays the pitch of the TTS recording. This phase only answers
"how long is this word in the song?" Consonants at the edges keep roughly
their spoken length. The vowel takes the rest of the note.

    python experiments/02_speech_based/match_rhythm.py --song twinkle_twinkle
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import soundfile as sf

from helpers.melody import musical_words, pair_spoken_words
from helpers.save_soundfile import save_soundfile
from helpers.singing import render_song
from helpers.song import add_song_argument, load_song, load_word_timings, output_directory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stretch each TTS word to the duration written in the score."
    )
    add_song_argument(parser)
    parser.add_argument("--play", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    song = load_song(args.song)
    payload, audio_path = load_word_timings(song["name"])
    score = song["score"]
    pairs = pair_spoken_words(payload["words"], musical_words(score))
    audio, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    sample_rate = int(sample_rate)

    print(f"Song:   {song['name']}")
    print(f"Speech: {audio_path}")
    print(f"Score:  {song['score_path']}")
    print(f"BPM:    {score['bpm']}")
    print(f"{'word':<10} {'note':>6} {'spoken s':>10} {'sung s':>8}")
    for pair in pairs:
        spoken = pair["source_end"] - pair["source_start"]
        print(f"{pair['text']:<10} {pair['note']:>6} {spoken:10.2f} {pair['seconds']:8.2f}")

    rendered, segments = render_song(audio, sample_rate, pairs, flatten_pitch=False)
    wav_path = save_soundfile(
        rendered, "02_02_rhythm", sample_rate, directory=output_directory(song["name"])
    )
    report = {
        "song": song["name"],
        "audio": str(wav_path.relative_to(PROJECT_ROOT)),
        "source_audio": str(audio_path.relative_to(PROJECT_ROOT)),
        "sample_rate": sample_rate,
        "bpm": score["bpm"],
        "pitch": "spoken",
        "words": segments,
    }
    report_path = wav_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved timeline: {report_path}")

    if not args.play:
        return
    import sounddevice as sd

    print("Playing speech in the song rhythm...")
    sd.play(rendered, sample_rate)
    sd.wait()
    print("Done.")


if __name__ == "__main__":
    main()
