"""Speech-based singing: one song folder in, one WAV out.

The lyric is spoken, each word is stretched to its score duration, and the
spoken pitch is replaced by the note. The vocal-tract shape stays the shape
of the speaking voice.
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from helpers.melody import musical_words, pair_spoken_words
from helpers.save_soundfile import save_soundfile
from helpers.singing import choose_octave, measure_pitch, render_song, spoken_pitch
from helpers.song import PROJECT_ROOT, load_song, output_directory

from singing_synthesis.speech import speak


def synthesize(song_name: str, octave: str | int | None = None) -> Path:
    """Sing ``songs/<song_name>/`` and return the path of the WAV file."""
    song = load_song(song_name)
    directory = output_directory(song["name"])
    print(f"Song:  {song['name']}")
    print(f"Voice: {song['voice']}")

    mp3_bytes, words = speak(song["lyrics"], song["voice"])
    save_soundfile(mp3_bytes, "02_01_speech", audio_format="mp3", directory=directory)
    speech_path = save_soundfile(mp3_bytes, "02_01_speech", audio_format="wav", directory=directory)
    info = sf.info(str(speech_path))
    _save_words(directory / "02_01_words.json", song["voice"], speech_path, words, info.duration, info.samplerate)

    audio, sample_rate = sf.read(str(speech_path), dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) != 1:
        audio = np.mean(audio, axis=1).astype(np.float32)
    sample_rate = int(sample_rate)
    pairs = pair_spoken_words(words, musical_words(song["score"]))

    spoken_hz = spoken_pitch(audio, sample_rate)
    selection = song["octave"] if octave is None else octave
    shift = _resolve_octave(selection, spoken_hz, [pair["note"] for pair in pairs])
    if spoken_hz is None:
        print("Spoken pitch: unknown")
    else:
        print(f"Spoken pitch: {spoken_hz:.1f} Hz")
    print(f"Octave shift: {shift:+d} semitones")

    rendered, segments = render_song(
        audio,
        sample_rate,
        pairs,
        flatten_pitch=True,
        pitch_shift_semitones=float(shift),
    )
    sung_path = save_soundfile(rendered, "02_03_sung", sample_rate, directory=directory)
    _write_report(sung_path, song, speech_path, sample_rate, spoken_hz, shift, rendered, segments)
    return sung_path


def _resolve_octave(selection, spoken_hz: float | None, notes: list[str]) -> int:
    if selection == "auto":
        if spoken_hz is None:
            print("No spoken pitch found. Using the written octave.")
            return 0
        return choose_octave(spoken_hz, notes)
    try:
        return int(selection)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "octave must be 'auto' or an integer number of semitones."
        ) from error


def _save_words(path: Path, voice: str, audio_path: Path, words: list[dict], duration: float, sample_rate: int) -> None:
    payload = {
        "voice": voice,
        "audio": str(audio_path.relative_to(PROJECT_ROOT)),
        "sample_rate": sample_rate,
        "duration": round(duration, 4),
        "words": words,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved word timings: {path}")
    print(f"Words: {len(words)}")


def _write_report(
    sung_path: Path,
    song: dict,
    speech_path: Path,
    sample_rate: int,
    spoken_hz: float | None,
    shift: int,
    rendered: np.ndarray,
    segments: list[dict],
) -> None:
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
        "audio": str(sung_path.relative_to(PROJECT_ROOT)),
        "source_audio": str(speech_path.relative_to(PROJECT_ROOT)),
        "sample_rate": sample_rate,
        "spoken_hz": None if spoken_hz is None else round(spoken_hz, 2),
        "octave_semitones": shift,
        "words": report_words,
    }
    report_path = sung_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report: {report_path}")
    if errors:
        print(f"Median absolute pitch error: {float(np.median(errors)):.2f} semitones")
