# Singing Voice Synthesis

This repository contains the software, hardware, experiments, and documentation developed in connection with a study thesis on the synthesis of singing voices from text and melody information.

The project investigates different approaches for generating synthetic singing voices and compares them with regard to pitch accuracy, timing, intelligibility, sound quality, implementation effort, and controllability.

The main focus is on two approaches:

1. **Speech-based synthesis**  
   Text is converted into speech using a Text-to-Speech (TTS) system. The resulting audio is then adapted to the given melody, for example by modifying pitch and timing.

2. **Phoneme-based synthesis**  
   Lyrics are decomposed into phonetic units and these units are explicitly assigned to musical notes and their durations.

An optional hardware demonstrator may also be developed. It can provide a simple interface for selecting and playing songs and may control a small robot synchronized with the synthesized singing.

## Project Goals

The main goals of the study project are:

- Investigate the fundamentals of speech and singing voice synthesis.
- Research existing approaches for synthetic singing voices.
- Implement and investigate suitable synthesis approaches.
- Generate singing voices from text and melody information.
- Evaluate the implemented approaches qualitatively.
- Compare the approaches regarding:
    - Pitch accuracy
    - Timing
    - Intelligibility
    - Sound quality
    - Implementation effort
    - Controllability
- Optionally demonstrate the results using a small robotic hardware system.

## Project Structure

```text
singing-voice-synthesis/
│
├── README.md
├── LICENSE
├── .gitignore
│
├── docs/
│   ├── thesis/
│   │   ├── thesis_de.pdf
│   │   └── thesis_en.pdf
│   │
│   ├── research/
│   │   ├── sources.md
│   │
│   └── images/
│
├── src/
│   └── singing_synthesis/
│
├── songs/
│   └── ...
│
├── hardware/
│
└── experiments/
```

### `docs/`

Contains documentation related to the study project.

- `thesis/` contains the current version of the study thesis and other relevant documents.
- `research/` contains research notes, literature references, and collected information.
- `images/` contains diagrams, photographs, and other documentation images.

Two public versions of the study thesis are provided:
```text
docs/
└── thesis/
├── thesis_de/
└── thesis_en/
```

> [!NOTE]
> The German version is the original version of the study thesis. However, some information may have been removed from the public version.

> [!WARNING]
> The English version was automatically translated and may therefore contain translation errors or inaccuracies.


### `src/`

Contains the singing voice synthesis system.

`singing_synthesis.synthesize` reads one song folder and writes one WAV file. From the project root:

```text
python -m singing_synthesis --song hot_cross_buns
```

The result is `generated/<song>/sung.wav`. The speech recording used as input to the pitch shift is kept beside it.

### `songs/`

One folder per song. The pipeline reads only that folder for everything it needs to know about the piece. Generated speech, timings, and audio go to `generated/<song>/`.

```text
songs/<name>/
├── lyrics.txt    text read by TTS
└── score.json    bpm, voice, octave, and one entry per syllable
```

A score entry has `syllable`, `word`, `note`, and `length`. Length `0.25` is a quarter note and `0.5` is a half note. Every syllable of one word must use the same note. `voice` is an Edge TTS voice name. `octave` is `"auto"` or a semitone offset such as `-12`.

Two songs are included, both public domain. `twinkle_twinkle` is the first two lines of Twinkle, Twinkle, Little Star (lyrics by Jane Taylor, 1806). `hot_cross_buns` is the traditional English nursery rhyme.

### `hardware/`

Contains all components related to the optional hardware demonstrator.

This may include:

- Electronic components and wiring
- Controller software
- Display and button control
- Servo and motor control
- 3D models and CAD files
- Circuit diagrams
- Assembly documentation

The hardware demonstrator is optional and is not the primary focus of the study project.

### `experiments/`

Contains experimental implementations and evaluation material.

`01_basic_audio/` plays a score as sine tones.

`speech_based/` is the speech pipeline. It has three phases:

1. `speak.py` speaks the lyric and stores one timing per word.
2. `match_rhythm.py` gives each word the duration from the score. The pitch stays spoken.
3. `shift_pitch.py` keeps that rhythm and moves each word onto its note.

The same run as one call is `python -m singing_synthesis --song <name>`. The phase scripts remain for listening to one step at a time.

`phoneme_based/phonemize.py --song <name>` is the first step of the phoneme pipeline. It lists the espeak phonemes of each score word beside the syllables in the score. It writes no audio.

`phoneme_based/assign_timing.py --song <name>` is the second step. It places those phonemes on the score syllables and gives each one a note and a duration. A consonant stays short. The vowel keeps the rest of the note. It writes no audio.

`phoneme_based/synthesize.py --song <name>` is the third step. It reads that timing and writes `generated/<name>/phoneme.wav`. Each vowel is a tone at the note frequency. Each consonant is a short noise.

`phoneme_based/formants.py --song <name>` is the fourth step. It keeps that timing and writes `generated/<name>/formant.wav`. Each vowel is a buzz at the note frequency, shaped by the vowel's formants. Consonants stay short noise.

`phoneme_based/voice.py --song <name>` is the fifth step. It writes `generated/<name>/voice.wav`. The buzz continues through voiced consonants. Voiceless consonants are filtered noise. Longer vowels get a light vibrato.

Experimental code does not necessarily represent the final implementation.

## Hardware Demonstrator

An optional hardware demonstrator may consist of a small controller with a display and buttons for selecting and starting songs.

```text
+-------------------+
|      Display      |
|   Song Selection  |
+---------+---------+
          |
    +-----+-----+
    |  Buttons  |
    +-----+-----+
          |
          v
+-------------------+
|     Controller    |
|   Raspberry Pi    |
+--------+----------+
         |
    +----+----+
    |         |
    v         v
 Speaker    Robot
            Movement
```

The intended interaction is to select a stored song using the display and buttons. Starting the song should trigger both audio playback and synchronized robot movement.

The hardware implementation may be extended or reduced depending on the progress of the core singing voice synthesis project.

## Development

The main software components are expected to be implemented in **Python**, particularly for audio processing, speech synthesis, experimentation, and evaluation.

The hardware demonstrator may also use Python for controller and hardware-related software, depending on the selected hardware platform.

The exact technologies and libraries will be determined during the implementation phase.

## License

The source code developed as part of this project is licensed under the MIT License.

Third-party software, libraries, models, datasets, and other external materials are subject to their respective licenses.