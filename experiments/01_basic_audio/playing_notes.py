"""
Play a song's melody as sine tones.

Notes, lengths, and tempo come from songs/<name>/score.json.

    python experiments/01_basic_audio/playing_notes.py --song twinkle_twinkle
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from helpers.melody import note_length_to_seconds, note_to_frequency
from helpers.save_soundfile import save_soundfile
from helpers.song import add_song_argument, load_song, output_directory

SAMPLE_RATE = 44100


def generate_note(note_name, duration_sec, sample_rate):
    freq = note_to_frequency(note_name)
    num_samples = int(sample_rate * duration_sec)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)

    # Generate sine wave
    audio = np.sin(2 * np.pi * freq * t)

    # Apply a tiny fade-in/fade-out envelope (10ms) to avoid clicking between repeated notes
    fade_len = min(int(sample_rate * 0.01), num_samples // 2)
    if fade_len > 0:
        fade = np.linspace(0, 1, fade_len)
        audio[:fade_len] *= fade
        audio[-fade_len:] *= fade[::-1]

    return audio


def generate_melody(sequence, bpm, sample_rate):
    audio_pieces = []
    for note_name, note_length in sequence:
        duration_sec = note_length_to_seconds(note_length, bpm)
        print(f"Generating: {note_name:<3} | Length: {note_length:<4} ({duration_sec:.2f}s) | {note_to_frequency(note_name):.2f} Hz")

        note_audio = generate_note(note_name, duration_sec, sample_rate)
        audio_pieces.append(note_audio)

    return np.concatenate(audio_pieces)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play the score as sine tones.")
    add_song_argument(parser)
    parser.add_argument("--no-play", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    song = load_song(args.song)
    score = song["score"]
    title = score.get("title", song["name"])
    bpm = int(score["bpm"])
    melody_sequence = [(item["note"], float(item["length"])) for item in score["notes"]]
    print(f"{title}")
    print(f"BPM: {bpm}")

    audio = generate_melody(melody_sequence, bpm, SAMPLE_RATE)

    save_soundfile(audio, "01_01_sine", SAMPLE_RATE, directory=output_directory(song["name"]))

    if args.no_play:
        return
    print("Playing melody...")
    sd.play(audio, SAMPLE_RATE)
    sd.wait()
    print("Done.")


if __name__ == "__main__":
    main()