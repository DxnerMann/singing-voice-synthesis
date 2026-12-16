# Singing Voice Synthesis

Study project on singing voice synthesis from a lyric and a melody. Two methods are implemented. Both read the same song folder and write audio under `generated/<song>/`.

The comparison axes are pitch accuracy, timing, intelligibility, sound quality, implementation effort, and controllability.

## The two methods

### 1. Speech-based synthesis

A text-to-speech voice speaks the lyric. The recording is then retimed and repitched onto the score. The vocal-tract shape of that voice is kept, so the result still sounds like the speaker holding notes.

The finished run is one command:

```bash
python -m singing_synthesis --song hot_cross_buns
```

What that command does:

1. Edge TTS speaks `lyrics.txt` with the voice named in the score and returns one timing per word.
2. Each word is stretched or squeezed to the duration of its score note. A short unvoiced edge, such as the burst of a stop, stays near its spoken length. The vowel takes the rest of the note.
3. WORLD splits the recording into pitch, spectral envelope, and aperiodicity. Voiced pitch is replaced by the score note. The spectral envelope stays, so the formants do not move with the new pitch. Unvoiced frames stay unvoiced.
4. A short glide joins notes that differ. Notes of about 0.7 s or longer get a light vibrato.

`octave` in the score is `"auto"` or a semitone offset. `"auto"` chooses −12, 0, or +12 so the notes sit near the speaking pitch. The intervals stay the intervals of the score. A low male voice therefore sings Twinkle one octave below the written melody.

This method needs one pitch per word. If a word in the score spans two different notes, the run stops. The beat inside a word is not placed, and a very short word stretched onto a long note gets thin.

The same three stages can be run alone. See [Experiments](#experiments).

### 2. Phoneme-based synthesis

No recording is used. The lyric is split into phonemes, each phoneme receives the note and a duration, and the waveform is built with a source-filter model.

The finished run is one command:

```bash
python -m singing_synthesis --song hot_cross_buns --method phoneme
```

The phoneme method sings the written notes. What that command does:

1. espeak lists the IPA phonemes of each score word. A word may have several notes. The speech method's one-pitch-per-word rule does not apply here.
2. The phonemes of a word are placed onto that word's syllables. A vowel is the nucleus. A single consonant between vowels starts the next syllable. In a cluster, the first consonant stays with the previous vowel and the rest start the next one. `ŋ` always stays, because it cannot start an English syllable. Inside a syllable the vowel keeps the note. Each consonant gets about 0.05 s, and the vowel gets the rest. On a very short note the consonants shrink so the vowel still receives half of the note.
3. A vowel is a glottal buzz at the written note frequency, passed through three resonators at the vowel's formant frequencies. Those frequencies are the male averages from Peterson and Barney. A diphthong glides from one vowel to the next. Voiced consonants (`n`, `l`, `w`, `b`, `z`, …) stay on the same buzz, with their own resonances. Voiceless consonants are filtered noise: `s` is a bright hiss, `p`, `t`, and `k` are short bursts, and `h` is a soft noise shaped like the following vowel. Vowels of 0.4 s or longer get a light vibrato.

The command also keeps the phoneme list as `03_01_phonemes.json` and the timings as `03_02_phoneme_timing.json`. `03_03_phoneme.wav` and `03_04_formant.wav` are earlier listening checks from the experiments: a sine plus white noise, then a buzz whose consonants are all the same noise. `03_05_voice.wav` is the method's result. The same steps can be run alone. See [Experiments](#experiments).

This method can give each syllable its own note. The voice is a formant synthesizer. It does not start from a recorded or neural voice, so it sounds less like a person than the speech method. Voiceless consonants are still noise, only filtered.

## Songs

One folder under `songs/` is one piece. Both methods read only that folder.

```text
songs/<name>/
├── lyrics.txt    text read by TTS
└── score.json    bpm, voice, octave, optional language, and one entry per syllable
```

A score entry has `syllable`, `word`, `note`, and `length`. Length `0.25` is a quarter note and `0.5` is a half note. One beat is a quarter note. `voice` is an Edge TTS voice name. The phoneme method uses it only to choose the espeak language, unless the score sets `language`. `octave` is used by the speech method only.

Two songs are included, both public domain. `twinkle_twinkle` is the first two lines of Twinkle, Twinkle, Little Star (lyrics by Jane Taylor, 1806). `hot_cross_buns` is the traditional English nursery rhyme. In both scores each word has one pitch, so the speech method can sing them.

## Where files go

Generated files are results. They are not stored in the song folder. The name starts with the experiment number and the step, so a file can be traced without opening it.

| Prefix | Written by | File |
| --- | --- | --- |
| `01_00` | `experiments/01_basic_audio/generate_basic_sine_wave.py` | `generated/01_00_basic_sine_wave.wav` |
| `01_01` | `experiments/01_basic_audio/playing_notes.py` | `generated/<song>/01_01_sine.wav` |
| `02_00` | `experiments/02_speech_based/speak_audio_only.py` | `02_00_speech_preview.wav` |
| `02_01` | `speak.py`, or `python -m singing_synthesis` | `02_01_speech.wav`, `02_01_speech.mp3`, `02_01_words.json` |
| `02_02` | `experiments/02_speech_based/match_rhythm.py` | `02_02_rhythm.wav`, `02_02_rhythm.json` |
| `02_03` | `shift_pitch.py`, or `python -m singing_synthesis` | `02_03_sung.wav`, `02_03_sung.json` |
| `03_01` | `phonemize.py`, or `--method phoneme` | `03_01_phonemes.json` |
| `03_02` | `assign_timing.py`, or `--method phoneme` | `03_02_phoneme_timing.json` |
| `03_03` | `experiments/03_phoneme_based/synthesize.py` | `03_03_phoneme.wav` |
| `03_04` | `experiments/03_phoneme_based/formants.py` | `03_04_formant.wav` |
| `03_05` | `voice.py`, or `--method phoneme` | `03_05_voice.wav` |

`02_00` speaks the lyric and saves no timings. Later speech steps do not read it. Step `00` is a side check. The chain is `01`, then `02`, then `03`.

Run the commands from the project root with the virtualenv Python.

## Project structure

```text
singing-voice-synthesis/
├── README.md
├── LICENSE
├── pyproject.toml
├── songs/                  lyric and score for each piece
├── generated/              audio and reports, one folder per song
├── src/singing_synthesis/  one pipeline for each method
├── helpers/                score, song loading, WORLD rendering, WAV writing
├── experiments/            numbered listening steps for both methods
├── docs/
│   ├── thesis/             thesis_de.pdf, thesis_en.pdf
│   ├── research/sources.md literature for the two methods
│   └── images/
└── hardware/               optional demonstrator, not implemented
```

`src/singing_synthesis` holds both finished methods. Neither pipeline imports `experiments/`.

- `python -m singing_synthesis --song <name>` is the speech method: song folder in, `02_03_sung.wav` out. It also keeps the spoken recording as `02_01_speech.wav`.
- `python -m singing_synthesis --song <name> --method phoneme` is the phoneme method: song folder in, `03_05_voice.wav` out. It also keeps `03_01_phonemes.json` and `03_02_phoneme_timing.json`.

`helpers/` is shared code. `melody.py` reads the score and turns note names into frequencies. `song.py` loads a song folder. `singing.py` is the WORLD retiming and pitch replacement used by the speech method. `save_soundfile.py` writes WAV and MP3 under `generated/`.

`experiments/` is how the methods were built, one audible step at a time. Those scripts call the same functions as `src/`. `03_03` and `03_04` are listening checks and are not part of either pipeline.

### Experiments

`01_basic_audio/` checks that a score can become sound. `generate_basic_sine_wave.py` writes a 440 Hz tone. `playing_notes.py --song <name>` plays the score as sine notes.

`02_speech_based/` is the speech method split into phases:

1. `speak.py` speaks the lyric and stores one timing per word.
2. `match_rhythm.py` gives each word the duration from the score. The pitch stays spoken.
3. `shift_pitch.py` keeps that rhythm and moves each word onto its note.

`sing.py` calls the same pipeline as `python -m singing_synthesis`.

`03_phoneme_based/` is the phoneme method:

1. `phonemize.py` lists espeak phonemes beside the score syllables. No audio.
2. `assign_timing.py` gives each phoneme a note and a duration. No audio.
3. `synthesize.py` plays vowels as sine tones and consonants as white noise.
4. `formants.py` replaces the sine with a buzz shaped by the vowel's formants. Every consonant is still the same noise.
5. `voice.py` keeps the buzz through voiced consonants, filters the voiceless noise, and adds vibrato on longer vowels.

## Documentation

`docs/thesis/thesis_de.pdf` is the original thesis. Some material may have been removed from this public copy. `docs/thesis/thesis_en.pdf` is a machine translation and may be inaccurate.

`docs/research/sources.md` lists the papers that describe the two methods, with the pages that match the implementation.

## Hardware

An optional demonstrator can select a song and play it while a small robot moves. The `hardware/` folder is reserved for that work. It is not part of the synthesis.

## Development

Python 3.11 or newer. From the repository root, with a virtualenv active:

```bash
pip install -e .
```

Audio processing uses NumPy and soundfile. The speech method uses Edge TTS for the speaking voice, so that command needs a network connection, and pyworld for WORLD. pyworld still imports `pkg_resources`, which current setuptools removed, so this environment keeps setuptools 80.9.0. The phoneme method uses phonemizer and needs the `espeak-ng` program installed on the machine. `--play` and the experiment scripts that play audio also need sounddevice.

## License

The source code of this project is MIT.

Third-party software, libraries, models, and datasets keep their own licenses.
