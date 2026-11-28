"""
Keep one buzz running through every voiced sound.

Vowels still use their formants. Voiced consonants (n, l, w, b, z, ...) stay
on that same buzz, with the resonances of the consonant. Only voiceless
sounds (p, t, k, s, h, ...) become noise, and each kind of noise is filtered:
a stop is a short burst, s is a bright hiss, h is a soft breath shaped like
the following vowel. Vowels longer than 0.4 s get a light vibrato.

The timing still comes from assign_timing.py.

    python experiments/phoneme_based/voice.py --song hot_cross_buns
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHONEME_DIR = Path(__file__).resolve().parent
for folder in (PROJECT_ROOT, PHONEME_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import formants
import synthesize
from helpers.save_soundfile import save_soundfile
from helpers.song import add_song_argument, output_directory

SAMPLE_RATE = formants.SAMPLE_RATE
VOWEL_AMPLITUDE = formants.VOWEL_AMPLITUDE
VIBRATO_DEPTH = 0.30
VIBRATO_HERTZ = 5.2
VIBRATO_AFTER = 0.40
GLIDE_SECONDS = 0.04
TRANSITION_SECONDS = 0.015
# Tie bars and length marks that espeak may glue onto a consonant.
MODIFIERS = formants.DIACRITICS | set("͜͡")

# Formants, role, and resonator bandwidths for a voiced consonant.
# The role selects how loud the buzz is, and whether noise is mixed in.
VOICED = {
    "m": ((280.0, 900.0, 2200.0), "nasal", (180.0, 250.0, 300.0)),
    "ɱ": ((280.0, 1100.0, 2200.0), "nasal", (180.0, 250.0, 300.0)),
    "n": ((280.0, 1500.0, 2500.0), "nasal", (180.0, 250.0, 300.0)),
    "ɳ": ((280.0, 1600.0, 2500.0), "nasal", (180.0, 250.0, 300.0)),
    "ɲ": ((280.0, 2000.0, 2800.0), "nasal", (180.0, 250.0, 300.0)),
    "ŋ": ((280.0, 1800.0, 2500.0), "nasal", (180.0, 250.0, 300.0)),
    "l": ((400.0, 1200.0, 2600.0), "approximant", (110.0, 150.0, 200.0)),
    "ɫ": ((400.0, 900.0, 2500.0), "approximant", (110.0, 150.0, 200.0)),
    "ɹ": ((350.0, 1100.0, 1600.0), "approximant", (110.0, 160.0, 180.0)),
    "ɻ": ((350.0, 1000.0, 1600.0), "approximant", (110.0, 160.0, 180.0)),
    "w": ((300.0, 700.0, 2200.0), "approximant", (100.0, 140.0, 200.0)),
    "j": ((300.0, 2100.0, 3000.0), "approximant", (100.0, 140.0, 200.0)),
    "ɥ": ((300.0, 1800.0, 2400.0), "approximant", (100.0, 140.0, 200.0)),
    "ʋ": ((350.0, 1200.0, 2400.0), "approximant", (110.0, 150.0, 200.0)),
    "b": ((200.0, 700.0, 2200.0), "stop", (160.0, 220.0, 280.0)),
    "d": ((200.0, 1400.0, 2500.0), "stop", (160.0, 220.0, 280.0)),
    "ɡ": ((200.0, 1600.0, 2300.0), "stop", (160.0, 220.0, 280.0)),
    "g": ((200.0, 1600.0, 2300.0), "stop", (160.0, 220.0, 280.0)),
    "ɾ": ((400.0, 1600.0, 2500.0), "flap", (140.0, 180.0, 240.0)),
    "v": ((300.0, 1200.0, 2400.0), "fricative", (140.0, 180.0, 240.0)),
    "ð": ((300.0, 1400.0, 2500.0), "fricative", (140.0, 180.0, 240.0)),
    "z": ((300.0, 1600.0, 2600.0), "fricative", (140.0, 180.0, 240.0)),
    "ʒ": ((300.0, 1800.0, 2600.0), "fricative", (140.0, 180.0, 240.0)),
}
LEVEL = {
    "vowel": 1.0,
    "nasal": 0.5,
    "approximant": 0.75,
    "stop": 0.4,
    "flap": 0.55,
    "fricative": 0.55,
}
# Voiceless recipes: envelope, filter, peak amplitude.
# A burst sits against the neighbouring vowel. A hiss fills the whole phoneme.
UNVOICED = {
    "h": ("hiss", "vowel", 0.14),
    "f": ("hiss", ("high", 1800.0), 0.11),
    "θ": ("hiss", ("high", 2000.0), 0.10),
    "s": ("hiss", ("high", 4500.0), 0.16),
    "ʃ": ("hiss", ("band", 1800.0, 5500.0), 0.15),
    "ç": ("hiss", ("high", 3000.0), 0.12),
    "x": ("hiss", ("band", 1000.0, 3000.0), 0.12),
    "p": ("burst", ("low", 1200.0), 0.20),
    "t": ("burst", ("high", 4000.0), 0.20),
    "k": ("burst", ("band", 1500.0, 4000.0), 0.20),
    "c": ("burst", ("band", 2000.0, 5000.0), 0.18),
    "ʔ": ("burst", ("band", 400.0, 2000.0), 0.10),
    "tʃ": ("burst", ("high", 3000.0), 0.18),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a continuous voiced source, with filtered voiceless sounds."
    )
    add_song_argument(parser)
    parser.add_argument("--no-play", action="store_true")
    return parser.parse_args()


def phone_key(phone: str) -> str:
    return "".join(character for character in phone if character not in MODIFIERS)


def voiced_consonant(phone: str):
    """Return formants, role, and bandwidths, or None when the phone is voiceless."""
    key = phone_key(phone)
    if key in VOICED:
        return VOICED[key]
    if key[:1] in VOICED and key not in UNVOICED:
        return VOICED[key[:1]]
    return None


def is_voiced(event: dict) -> bool:
    if event["kind"] == "vowel":
        return True
    return voiced_consonant(event["phoneme"]) is not None


def events_of(timing: dict) -> list[dict]:
    events = []
    for word in timing["words"]:
        for syllable in word["syllables"]:
            for phone in syllable["phonemes"]:
                events.append(
                    {
                        "word": word["text"],
                        "note": syllable["note"],
                        "frequency": float(syllable["frequency"]),
                        "phoneme": phone["phoneme"],
                        "kind": phone["kind"],
                        "seconds": float(phone["seconds"]),
                    }
                )
    return events


def sample_count(seconds: float, sample_rate: int) -> int:
    return max(0, int(round(seconds * sample_rate)))


def glottal_track(frequency: np.ndarray, sample_rate: int) -> np.ndarray:
    """Same pulse shape as the formant step, with a pitch that can move."""
    phase = np.cumsum(frequency / sample_rate) % 1.0
    open_at = 0.35
    close_at = 0.40
    flow = np.zeros(frequency.size, dtype=np.float64)
    opening = phase < open_at
    closing = (phase >= open_at) & (phase < close_at)
    flow[opening] = 0.5 * (1.0 - np.cos(np.pi * phase[opening] / open_at))
    closing_phase = (phase[closing] - open_at) / (close_at - open_at)
    flow[closing] = np.cos(0.5 * np.pi * closing_phase)
    derivative = np.diff(flow, prepend=flow[0])
    derivative -= float(np.mean(derivative))
    peak = float(np.max(np.abs(derivative)))
    if peak > 0:
        derivative /= peak
    return derivative


def pitch_track(run: list[dict], sample_rate: int) -> np.ndarray:
    """Steady notes, a short glide when the note changes, vibrato on long vowels."""
    pieces = []
    spans = []
    cursor = 0
    for event in run:
        count = sample_count(event["seconds"], sample_rate)
        pieces.append(np.full(count, event["frequency"], dtype=np.float64))
        spans.append((cursor, cursor + count, event))
        cursor += count
    if cursor == 0:
        return np.zeros(0, dtype=np.float64)
    frequency = np.concatenate(pieces)
    glide = int(sample_rate * GLIDE_SECONDS)
    for index in range(len(spans) - 1):
        _, boundary, _ = spans[index]
        left = run[index]["frequency"]
        right = run[index + 1]["frequency"]
        if abs(left - right) < 0.5 or glide < 2:
            continue
        start = max(0, boundary - glide // 2)
        end = min(frequency.size, boundary + glide // 2)
        frequency[start:end] = np.linspace(left, right, end - start)
    for start, end, event in spans:
        if event["kind"] != "vowel" or event["seconds"] < VIBRATO_AFTER or end <= start:
            continue
        time = np.arange(end - start) / sample_rate
        depth = event["frequency"] * (2.0 ** (VIBRATO_DEPTH / 12.0) - 1.0)
        fade_in = np.clip(time / 0.08, 0.0, 1.0)
        frequency[start:end] += fade_in * depth * np.sin(2.0 * np.pi * VIBRATO_HERTZ * time)
    return np.maximum(frequency, 40.0)


def formant_tracks(run: list[dict], sample_rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample formants, bandwidths, and loudness. Neighbours blend over 15 ms."""
    formant_rows = []
    bandwidth_rows = []
    level_rows = []
    roles = []
    for event in run:
        count = sample_count(event["seconds"], sample_rate)
        if event["kind"] == "vowel":
            start, end, _ = formants.vowel_targets(event["phoneme"])
            track = formants.formant_track(start, end, count)
            bands = np.tile(np.asarray(formants.BANDWIDTHS, dtype=np.float64), (count, 1))
            role = "vowel"
        else:
            target, role, bands_triple = voiced_consonant(event["phoneme"])
            track = np.repeat(np.asarray(target, dtype=np.float64).reshape(1, 3), count, axis=0)
            bands = np.tile(np.asarray(bands_triple, dtype=np.float64), (count, 1))
        if count == 0:
            continue
        formant_rows.append(track)
        bandwidth_rows.append(bands)
        level_rows.append(np.full(count, LEVEL[role]))
        roles.append((role, count))
    frequencies = np.vstack(formant_rows)
    bandwidths = np.vstack(bandwidth_rows)
    levels = np.concatenate(level_rows)
    width = int(sample_rate * TRANSITION_SECONDS)
    if width >= 3 and frequencies.shape[0] > width:
        kernel = np.hanning(width)
        kernel /= kernel.sum()
        for index in range(3):
            frequencies[:, index] = np.convolve(frequencies[:, index], kernel, mode="same")
        levels = np.convolve(levels, np.ones(width) / width, mode="same")
    return frequencies, bandwidths, levels


def render_voiced_run(run: list[dict], sample_rate: int, noise) -> np.ndarray:
    frequency = pitch_track(run, sample_rate)
    if frequency.size == 0:
        return np.zeros(0, dtype=np.float64)
    formant_track, bandwidths, levels = formant_tracks(run, sample_rate)
    source = glottal_track(frequency, sample_rate) * levels
    audio = formants.resonate(source, formant_track, sample_rate, bandwidths)
    cursor = 0
    for event in run:
        count = sample_count(event["seconds"], sample_rate)
        voiced = voiced_consonant(event["phoneme"]) if event["kind"] != "vowel" else None
        if voiced is not None and voiced[1] == "fricative":
            audio[cursor:cursor + count] += fricative_noise(
                audio[cursor:cursor + count], event["phoneme"], sample_rate, noise
            )
        cursor += count
    if not np.isfinite(audio).all():
        phones = " ".join(event["phoneme"] for event in run)
        raise RuntimeError(f"Voiced filter became unstable on {phones!r}.")
    audio = formants.fade(audio, sample_rate, 0.006)
    return formants.scale_to_peak(audio, VOWEL_AMPLITUDE)


def fricative_noise(buzz: np.ndarray, phone: str, sample_rate: int, noise) -> np.ndarray:
    """A little hiss on top of a voiced fricative, quieter than the buzz."""
    key = phone_key(phone)
    cutoff = 3500.0 if key[:1] in {"z", "ʒ"} else 1200.0
    hiss = np.asarray(noise.uniform(-1.0, 1.0, buzz.size), dtype=np.float64)
    hiss = highpass(hiss, cutoff, sample_rate)
    buzz_rms = float(np.sqrt(np.mean(buzz * buzz)))
    hiss_rms = float(np.sqrt(np.mean(hiss * hiss)))
    if buzz_rms < 1e-8 or hiss_rms < 1e-8:
        return np.zeros(buzz.size, dtype=np.float64)
    return hiss * (0.45 * buzz_rms / hiss_rms)


def render_unvoiced(events: list[dict], index: int, sample_rate: int, noise) -> np.ndarray:
    event = events[index]
    count = sample_count(event["seconds"], sample_rate)
    if count == 0:
        return np.zeros(0, dtype=np.float64)
    key = phone_key(event["phoneme"])
    recipe = UNVOICED.get(key) or UNVOICED.get(key[:1])
    if recipe is None:
        recipe = ("hiss", ("band", 1000.0, 4000.0), 0.12)
    envelope_name, shape, amplitude = recipe
    raw = np.asarray(noise.uniform(-1.0, 1.0, count), dtype=np.float64)
    if shape == "vowel":
        target = following_vowel(events, index)
        track = np.repeat(np.asarray(target, dtype=np.float64).reshape(1, 3), count, axis=0)
        audio = formants.resonate(raw, track, sample_rate, (200.0, 250.0, 300.0))
    else:
        audio = filter_noise(raw, shape, sample_rate)
    audio = scale_peak(audio, amplitude)
    if envelope_name == "burst":
        audio *= burst_window(count, sample_rate, release_at_end(events, index))
    else:
        audio = formants.fade(audio, sample_rate, 0.005)
    return audio


def following_vowel(events: list[dict], index: int) -> tuple[float, float, float]:
    for later in events[index + 1:index + 4]:
        if later["kind"] == "vowel":
            start, _, _ = formants.vowel_targets(later["phoneme"])
            return start
    return formants.VOWELS["ə"]


def release_at_end(events: list[dict], index: int) -> bool:
    """An onset burst sits at the end of the stop, just before the vowel."""
    if index + 1 < len(events) and is_voiced(events[index + 1]):
        return True
    return False


def burst_window(count: int, sample_rate: int, at_end: bool) -> np.ndarray:
    burst = min(count, max(1, int(sample_rate * 0.018)))
    window = np.zeros(count, dtype=np.float64)
    start = count - burst if at_end else 0
    window[start:start + burst] = np.hanning(burst)
    return window


def filter_noise(audio: np.ndarray, shape, sample_rate: int) -> np.ndarray:
    kind = shape[0]
    if kind == "high":
        return highpass(audio, shape[1], sample_rate)
    if kind == "low":
        return lowpass(audio, shape[1], sample_rate)
    high = highpass(audio, shape[1], sample_rate)
    return lowpass(high, shape[2], sample_rate)


def highpass(audio: np.ndarray, cutoff: float, sample_rate: int) -> np.ndarray:
    return biquad(audio, *rbj(cutoff, sample_rate, high=True))


def lowpass(audio: np.ndarray, cutoff: float, sample_rate: int) -> np.ndarray:
    return biquad(audio, *rbj(cutoff, sample_rate, high=False))


def rbj(cutoff: float, sample_rate: int, high: bool) -> tuple[float, float, float, float, float]:
    """One biquad section from the Audio EQ Cookbook, Q = 0.7."""
    cutoff = min(cutoff, sample_rate * 0.45)
    omega = 2.0 * np.pi * cutoff / sample_rate
    cosine = float(np.cos(omega))
    alpha = float(np.sin(omega) / (2.0 * 0.707))
    if high:
        b0 = (1.0 + cosine) / 2.0
        b1 = -(1.0 + cosine)
        b2 = (1.0 + cosine) / 2.0
    else:
        b0 = (1.0 - cosine) / 2.0
        b1 = 1.0 - cosine
        b2 = (1.0 - cosine) / 2.0
    a0 = 1.0 + alpha
    a1 = -2.0 * cosine
    a2 = 1.0 - alpha
    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


def biquad(audio, b0, b1, b2, a1, a2) -> np.ndarray:
    output = np.empty(audio.size, dtype=np.float64)
    x1 = x2 = y1 = y2 = 0.0
    for index, sample in enumerate(audio):
        current = b0 * sample + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        output[index] = current
        x2 = x1
        x1 = sample
        y2 = y1
        y1 = current
    return output


def scale_peak(audio: np.ndarray, target: float) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-8:
        return audio
    return audio * (target / peak)


def describe(event: dict) -> str:
    if event["kind"] == "vowel":
        start, end, known = formants.vowel_targets(event["phoneme"])
        label = formants._formant_label(start, end)
        if event["seconds"] >= VIBRATO_AFTER:
            label += "  vibrato"
        if not known:
            label += "  (schwa)"
        return label
    voiced = voiced_consonant(event["phoneme"])
    if voiced is not None:
        return voiced[1]
    key = phone_key(event["phoneme"])
    recipe = UNVOICED.get(key) or UNVOICED.get(key[:1])
    if recipe is None:
        return "hiss"
    return "burst" if recipe[0] == "burst" else "hiss"


def render_song(timing: dict, sample_rate: int) -> np.ndarray:
    song_events = events_of(timing)
    noise = np.random.default_rng(0)
    pieces = []
    previous_word = None
    index = 0
    while index < len(song_events):
        if is_voiced(song_events[index]):
            end = index + 1
            while end < len(song_events) and is_voiced(song_events[end]):
                end += 1
            pieces.append(render_voiced_run(song_events[index:end], sample_rate, noise))
            described = song_events[index:end]
            index = end
        else:
            pieces.append(render_unvoiced(song_events, index, sample_rate, noise))
            described = song_events[index:index + 1]
            index += 1
        for event in described:
            word = event["word"] if event["word"] != previous_word else ""
            previous_word = event["word"]
            print(
                f"{word:<12} {event['phoneme']:<6} {event['note']:<6} "
                f"{event['frequency']:>7.2f} Hz  {describe(event)}"
            )
    if not pieces:
        raise ValueError("The timing list has no phonemes to render.")
    return np.concatenate(pieces)


def main() -> None:
    args = parse_args()
    timing = synthesize.load_timing(args.song)
    print(f"Song: {timing.get('song', args.song)}")
    print(f"{'word':<12} {'phone':<6} {'note':<6} frequency  sound")
    audio = render_song(timing, SAMPLE_RATE)
    save_soundfile(audio, "voice", SAMPLE_RATE, directory=output_directory(args.song))
    if args.no_play:
        return
    print("Playing voice...")
    sd.play(audio, SAMPLE_RATE)
    sd.wait()
    print("Done.")


if __name__ == "__main__":
    main()
