"""
Move each timed word onto its note.

The rhythm phase has already decided how long every word is. This phase
keeps that length and replaces the spoken pitch. Voiced frames hold the
note. Unvoiced consonants stay noisy, and the vocal-tract shape stays the
shape of the TTS voice.

The octave comes from the score. "auto" picks -12, 0, or +12 so the notes
sit near the speaking pitch. The intervals stay the intervals of the score.

    python experiments/02_speech_based/shift_pitch.py --song twinkle_twinkle
    python experiments/02_speech_based/shift_pitch.py --song twinkle_twinkle --octave 0
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import soundfile as sf

from helpers.melody import musical_words, pair_spoken_words
from helpers.save_soundfile import save_soundfile
from helpers.singing import choose_octave, measure_pitch, render_song, spoken_pitch
from helpers.song import add_song_argument, load_song, load_word_timings, output_directory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Shift each spoken word onto the note in the score."
    )
    add_song_argument(parser)
    parser.add_argument(
        "--octave",
        default=None,
        help="Override the score octave. 'auto' or an integer number of semitones.",
    )
    parser.add_argument("--play", action="store_true")
    return parser.parse_args()


def resolve_octave(selection: str, spoken_hz: float | None, notes: list[str]) -> int:
    if selection == "auto":
        if spoken_hz is None:
            print("No spoken pitch found. Using the written octave.")
            return 0
        return choose_octave(spoken_hz, notes)
    try:
        octave = int(selection)
    except ValueError as error:
        raise ValueError("--octave must be 'auto' or an integer number of semitones.") from error
    return octave


def main() -> None:
    args = parse_args()
    song = load_song(args.song)
    payload, audio_path = load_word_timings(song["name"])
    score = song["score"]
    pairs = pair_spoken_words(payload["words"], musical_words(score))
    audio, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) != 1:
        audio = np.mean(audio, axis=1).astype(np.float32)
    sample_rate = int(sample_rate)

    spoken_hz = spoken_pitch(audio, sample_rate)
    selection = song["octave"] if args.octave is None else args.octave
    octave = resolve_octave(str(selection), spoken_hz, [pair["note"] for pair in pairs])
    print(f"Song:   {song['name']}")
    print(f"Speech: {audio_path}")
    if spoken_hz is None:
        print("Spoken pitch: unknown")
    else:
        print(f"Spoken pitch: {spoken_hz:.1f} Hz")
    print(f"Octave shift: {octave:+d} semitones")

    rendered, segments = render_song(
        audio,
        sample_rate,
        pairs,
        flatten_pitch=True,
        pitch_shift_semitones=float(octave),
    )
    wav_path = save_soundfile(
        rendered, "02_03_sung", sample_rate, directory=output_directory(song["name"])
    )

    print(
        f"{'word':<10} {'note':>6} {'target Hz':>10} "
        f"{'heard Hz':>10} {'error st':>10}"
    )
    errors = []
    report_words = []
    for segment in segments:
        start = int(round(segment["start"] * sample_rate))
        end = int(round(segment["end"] * sample_rate))
        heard = measure_pitch(rendered[start:end], sample_rate)
        target = float(segment["target_hz"])
        error = None if heard is None else float(12.0 * np.log2(heard / target))
        if error is not None:
            errors.append(abs(error))
        heard_text = "-" if heard is None else f"{heard:.1f}"
        error_text = "-" if error is None else f"{error:+.2f}"
        print(
            f"{segment['text']:<10} {segment['note']:>6} {target:10.1f} "
            f"{heard_text:>10} {error_text:>10}"
        )
        report_words.append(
            {
                **segment,
                "measured_hz": None if heard is None else round(heard, 2),
                "error_semitones": None if error is None else round(error, 3),
            }
        )

    report = {
        "song": song["name"],
        "audio": str(wav_path.relative_to(PROJECT_ROOT)),
        "source_audio": str(audio_path.relative_to(PROJECT_ROOT)),
        "sample_rate": sample_rate,
        "spoken_hz": None if spoken_hz is None else round(spoken_hz, 2),
        "octave_semitones": octave,
        "words": report_words,
    }
    report_path = wav_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report: {report_path}")
    if errors:
        print(f"Median absolute pitch error: {float(np.median(errors)):.2f} semitones")

    if not args.play:
        return
    import sounddevice as sd

    print("Playing sung melody...")
    sd.play(rendered, sample_rate)
    sd.wait()
    print("Done.")


if __name__ == "__main__":
    main()
