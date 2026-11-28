"""Turn spoken words into timed, pitched notes.

WORLD splits a recording into pitch, the vocal-tract shape, and noise.
Timing changes by repeating or skipping those frames. Pitch changes by
replacing the pitch of voiced frames and leaving the vocal-tract shape in
place, so the speaker does not turn into a different person.
"""

import warnings

import numpy as np

warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

from helpers.melody import note_to_frequency

try:
    import pyworld as pw
except ImportError as error:
    raise SystemExit(
        "pyworld is required for the singing phases. "
        f"Install it with: pip install pyworld\n{error}"
    ) from error

FRAME_PERIOD_MS = 5.0
MAX_EDGE_SECONDS = 0.12
VIBRATO_MIN_SECONDS = 0.7
VIBRATO_SEMITONES = 0.35
VIBRATO_HERTZ = 5.2
VIBRATO_ONSET_SECONDS = 0.16
GLIDE_SECONDS = 0.07


def render_song(
    audio: np.ndarray,
    sample_rate: int,
    pairs: list[dict],
    flatten_pitch: bool,
    pitch_shift_semitones: float = 0.0,
) -> tuple[np.ndarray, list[dict]]:
    """Place every word on the musical timeline and resynthesize it.

    With ``flatten_pitch`` false, each word keeps its spoken pitch and only
    changes length. With it true, voiced frames hold the word's note.
    """
    sample_rate = int(sample_rate)
    source = _mono(audio)
    output_parts = []
    segments = []
    cursor = 0
    previous_hz = None

    for pair in pairs:
        target_hz = _shifted_frequency(pair["note"], pitch_shift_semitones)
        start = _sample_at(pair["source_start"], sample_rate, source.size)
        end = _sample_at(pair["source_end"], sample_rate, source.size)
        if end <= start:
            raise ValueError(f"Word {pair['text']!r} has no audio samples.")

        target_samples = max(1, int(round(pair["seconds"] * sample_rate)))
        rendered = render_word(
            source[start:end],
            sample_rate,
            target_samples,
            target_hz if flatten_pitch else None,
            None if not flatten_pitch else previous_hz,
        )
        output_parts.append(rendered)
        segments.append(
            {
                "text": pair["text"],
                "note": pair["note"],
                "target_hz": None if not flatten_pitch else round(target_hz, 2),
                "start": round(cursor / sample_rate, 4),
                "end": round((cursor + rendered.size) / sample_rate, 4),
                "samples": int(rendered.size),
            }
        )
        cursor += rendered.size
        if flatten_pitch:
            previous_hz = target_hz

    if not output_parts:
        raise ValueError("The score produced no audio.")
    return np.concatenate(output_parts), segments


def render_word(
    audio: np.ndarray,
    sample_rate: int,
    target_samples: int,
    target_hz: float | None,
    previous_hz: float | None,
) -> np.ndarray:
    """Resynthesize one word at ``target_samples``.

    ``target_hz`` none keeps the spoken pitch. A number replaces the pitch
    of voiced frames and glides in from ``previous_hz``.
    """
    spoken = _trim_silence(_mono(audio), sample_rate)
    reference_rms = _rms(spoken)
    if spoken.size < 8 or reference_rms < 1e-5:
        return np.zeros(target_samples, dtype=np.float32)

    features = _analyze(spoken, sample_rate)
    index = _frame_index(features["f0"] > 0, _frame_count(target_samples, sample_rate))
    mapped_f0 = _sample_series(features["f0"], index)
    spectrum = _sample_frames(features["spectrum"], index)
    aperiodicity = _sample_frames(features["aperiodicity"], index)

    if target_hz is None:
        new_f0 = mapped_f0
    else:
        voiced = _fill_short_gaps(mapped_f0 > 0)
        times = np.arange(index.size, dtype=np.float64) * FRAME_PERIOD_MS / 1000.0
        curve = _pitch_curve(times, target_hz, previous_hz, target_samples / sample_rate)
        new_f0 = np.where(voiced, curve, 0.0)

    synthesized = pw.synthesize(
        new_f0.astype(np.float64),
        spectrum.astype(np.float64),
        aperiodicity.astype(np.float64),
        sample_rate,
        FRAME_PERIOD_MS,
    )
    fitted = _fit_length(np.asarray(synthesized, dtype=np.float32), target_samples)
    fitted = _match_rms(fitted - float(np.mean(fitted)), reference_rms)
    return _edge_fade(fitted, sample_rate)


def spoken_pitch(audio: np.ndarray, sample_rate: int) -> float | None:
    """Median voiced fundamental frequency of a recording, in Hz."""
    samples = _mono(audio)
    if samples.size < int(0.05 * sample_rate):
        return None
    features = _analyze(samples, sample_rate)
    voiced = features["f0"][features["f0"] > 0]
    if voiced.size == 0:
        return None
    return float(np.median(voiced))


def choose_octave(spoken_hz: float, notes: list[str]) -> int:
    """Pick -12, 0, or +12 so the melody sits near the speaking pitch.

    The cost cares most about the largest jump. A small median with one
    note a octave away still sounds strained.
    """
    best_octave = 0
    best_cost = None
    for octave in (-12, 0, 12):
        shifts = [
            abs(12.0 * np.log2(_shifted_frequency(note, octave) / spoken_hz))
            for note in notes
        ]
        cost = float(np.max(shifts) + 0.25 * np.median(shifts))
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_octave = octave
    return best_octave


def measure_pitch(audio: np.ndarray, sample_rate: int) -> float | None:
    """Median voiced pitch of one rendered note, in Hz."""
    return spoken_pitch(audio, sample_rate)


def _analyze(audio: np.ndarray, sample_rate: int) -> dict:
    samples = np.ascontiguousarray(_mono(audio), dtype=np.float64)
    peak = float(np.max(np.abs(samples)))
    if peak > 1.0:
        samples = samples / peak
    f0, _time = pw.harvest(
        samples,
        sample_rate,
        f0_floor=60.0,
        f0_ceil=750.0,
        frame_period=FRAME_PERIOD_MS,
    )
    f0 = np.ascontiguousarray(pw.stonemask(samples, f0, _time, sample_rate), dtype=np.float64)
    spectrum = np.ascontiguousarray(pw.cheaptrick(samples, f0, _time, sample_rate), dtype=np.float64)
    aperiodicity = np.ascontiguousarray(pw.d4c(samples, f0, _time, sample_rate), dtype=np.float64)
    return {"f0": f0, "spectrum": spectrum, "aperiodicity": aperiodicity}


def _frame_count(target_samples: int, sample_rate: int) -> int:
    hop = sample_rate * FRAME_PERIOD_MS / 1000.0
    return max(1, int(round(target_samples / hop)))


def _frame_index(voiced: np.ndarray, target_frames: int) -> np.ndarray:
    """Map output frames onto input frames, holding consonants near their length.

    Voiced frames are the vowel and take up whatever time is left. Unvoiced
    edges stay near their spoken length, capped so a long rest cannot eat
    the note.
    """
    count = int(voiced.size)
    if count == 0 or target_frames <= 1 or not np.any(voiced):
        return np.linspace(0, max(count - 1, 0), target_frames)

    first = int(np.argmax(voiced))
    last = int(count - 1 - np.argmax(voiced[::-1]))
    max_edge = max(1, int(round(MAX_EDGE_SECONDS * 1000.0 / FRAME_PERIOD_MS)))
    lead = min(first, max_edge, max(0, target_frames // 3))
    trail = min(max(count - 1 - last, 0), max_edge, max(0, target_frames // 3))
    body = target_frames - lead - trail
    if body < 2 or last <= first:
        return np.linspace(0, count - 1, target_frames)

    parts = []
    if lead:
        parts.append(np.linspace(0, max(first - 1, 0), lead, endpoint=False))
    parts.append(np.linspace(first, last, body))
    if trail:
        parts.append(np.linspace(last, count - 1, trail))
    index = np.concatenate(parts)
    if index.size != target_frames:
        index = np.interp(
            np.linspace(0.0, 1.0, target_frames),
            np.linspace(0.0, 1.0, index.size),
            index,
        )
    return np.clip(index, 0, count - 1)


def _pitch_curve(
    times: np.ndarray,
    target_hz: float,
    previous_hz: float | None,
    duration: float,
) -> np.ndarray:
    curve = np.full(times.shape, target_hz, dtype=np.float64)
    if previous_hz is not None and previous_hz > 0 and abs(np.log2(target_hz / previous_hz)) > 0.02:
        attack = min(GLIDE_SECONDS, duration * 0.3)
        ramp = np.clip(times / attack, 0.0, 1.0)
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        curve = previous_hz * np.power(target_hz / previous_hz, ramp)

    if duration >= VIBRATO_MIN_SECONDS:
        fade = np.clip((times - VIBRATO_ONSET_SECONDS) / 0.08, 0.0, 1.0)
        vibrato = np.sin(2.0 * np.pi * VIBRATO_HERTZ * np.maximum(times - VIBRATO_ONSET_SECONDS, 0.0))
        curve = curve * np.power(2.0, (VIBRATO_SEMITONES * vibrato * fade) / 12.0)
    return curve


def _fill_short_gaps(voiced: np.ndarray, max_hole: int = 3) -> np.ndarray:
    filled = np.asarray(voiced, dtype=bool).copy()
    if not np.any(filled):
        return filled
    first = int(np.argmax(filled))
    last = int(filled.size - 1 - np.argmax(filled[::-1]))
    index = first
    while index <= last:
        if filled[index]:
            index += 1
            continue
        hole = index
        while hole <= last and not filled[hole]:
            hole += 1
        if hole - index <= max_hole:
            filled[index:hole] = True
        index = hole
    return filled


def _sample_frames(feature: np.ndarray, index: np.ndarray) -> np.ndarray:
    left = np.floor(index).astype(int)
    right = np.minimum(left + 1, feature.shape[0] - 1)
    fraction = (index - left)[:, None]
    return feature[left] * (1.0 - fraction) + feature[right] * fraction


def _sample_series(values: np.ndarray, index: np.ndarray) -> np.ndarray:
    left = np.floor(index).astype(int)
    right = np.minimum(left + 1, values.size - 1)
    fraction = index - left
    return values[left] * (1.0 - fraction) + values[right] * fraction


def _shifted_frequency(note: str, semitones: float) -> float:
    return note_to_frequency(note) * (2.0 ** (semitones / 12.0))


def _trim_silence(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    magnitude = np.abs(audio)
    peak = float(np.max(magnitude)) if audio.size else 0.0
    if peak < 1e-5:
        return audio
    hot = np.flatnonzero(magnitude >= max(1e-4, 0.02 * peak))
    if hot.size == 0:
        return audio
    pad = int(0.01 * sample_rate)
    start = max(0, int(hot[0]) - pad)
    end = min(audio.size, int(hot[-1]) + 1 + pad)
    return audio[start:end]


def _edge_fade(audio: np.ndarray, sample_rate: int, seconds: float = 0.006) -> np.ndarray:
    fade = min(int(seconds * sample_rate), audio.size // 4)
    if fade < 2:
        return audio
    faded = audio.copy()
    ramp = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)
    faded[:fade] *= ramp
    faded[-fade:] *= ramp[::-1]
    return faded


def _match_rms(audio: np.ndarray, reference_rms: float) -> np.ndarray:
    current = _rms(audio)
    if current < 1e-6 or reference_rms < 1e-6:
        return audio
    scaled = audio * (reference_rms / current)
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.98:
        scaled = scaled * (0.98 / peak)
    return scaled.astype(np.float32)


def _fit_length(audio: np.ndarray, count: int) -> np.ndarray:
    if audio.size == count:
        return audio.astype(np.float32)
    if audio.size > count:
        return audio[:count].astype(np.float32)
    return np.pad(audio, (0, count - audio.size)).astype(np.float32)


def _rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))


def _mono(audio: np.ndarray) -> np.ndarray:
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 2:
        samples = np.mean(samples, axis=1).astype(np.float32)
    return np.ascontiguousarray(samples, dtype=np.float32)


def _sample_at(seconds: float, sample_rate: int, limit: int) -> int:
    return min(limit, max(0, int(round(seconds * sample_rate))))
