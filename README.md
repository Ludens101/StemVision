# StemVision — Local AI Music Analysis & Sheet Music Studio

**StemVision** is a 100% local, privacy-first web studio that takes any audio or video file (MP3, WAV, FLAC, OGG, M4A, MP4, MKV, MOV) and splits it into isolated instrument stems while generating synchronized **musical staff scores**, **Viterbi-optimized guitar/bass TABs**, **drum notation**, **chords**, **MIDI exports**, and **word-by-word karaoke lyrics**.

All neural models run locally on your machine (NVIDIA CUDA GPU or CPU) and are cached in `models_cache/` for completely offline use after the first run.

---

## Interface

The studio opens on the sheet you play from, with all parts lined up below it on one timeline.

- **One sheet per part**: scrolling TAB, staff, piano roll or drum hits, big follow-along lyrics, a full written score to print, or a note list.
- **Practice tools**: 30–150% speed **without changing the pitch**, gapless loops (drag across the bar numbers), a metronome that follows the song's real beats, a one-bar count-in before playing and before each loop, mute/solo/volume per part.
- **Chords on the beat**: major, minor, power, 7th, m7 and sus chords, found from the transcribed notes and the bass. Click a chord to change its name or start, everywhere in the song if you like.
- **Backing tracks**: download the song without your part as MP3 or WAV, at any speed, whole or just the loop, with a count-in or click if you like.
- **MusicXML export**: open one part or the whole score in MuseScore, Guitar Pro or Sibelius, with staff, TAB, chords, lyrics and sections as on screen.
- **Transpose**: up to 7 semitones up or down. Sound, notes, TAB, chords, MIDI, MusicXML and backing tracks all move; drums keep their sound and the saved song keeps its key.
- **Triplets and swing**: found beat by beat from all parts and written properly in the score, TAB and MusicXML. Make a beat a triplet by hand with one key, or set the rhythm of the whole song under *View*.
- **Speed trainer**: repeats a loop and plays it a little faster each time, for example from 60% to 100% in steps of 5%.
- **Sections**: name the verse, chorus or solo, then jump there or loop it with a click. *Find* suggests them from the sound of each part and the lyrics.
- **Backups**: save one song (*Download → Back up this song*) or all of them (*Library*) as a `.stemvision` file with the audio and everything you edited, and restore it here or on another computer. Restoring only adds songs, it never changes one you have.
- **Folders**: sort songs into folders in the *Library*. Drag a song onto a folder or use the button next to it; deleting a folder keeps its songs.
- **Song names**: give a song a proper title and artist in the *Library*; downloads use them too.
- **Real bar lines**: bars follow the beats of the performance instead of one fixed tempo.
- **Analyze again**: recognizes the notes, drums, beats, chords and lyrics of a saved song once more from its separated audio, for example after an update. The round arrow in the *Library* does it for one song, *Analyze all songs again* for all of them in one go. What you corrected by hand can be kept.
- **Edit notes**: fix what the AI got wrong in TAB or on the piano roll. Drag a note, type a fret, move it to another string, add or delete notes, with undo. Every change is saved at once and shows up in the TAB, the score and the MIDI files. Drum hits can be corrected the same way. After one hit is moved to another drum, the rest of its run can follow with one click.
- **Compact songs**: audio is stored as FLAC, about a quarter of the size with identical sound. *Library → Make songs smaller* converts songs saved by earlier versions, and checks every file before the original goes.
- **Keyboard control**: see *More → Keyboard shortcuts*. English and Ukrainian.

---

## Features

- **6-Stem Neural Separation (`Demucs`)**
  - **Best quality**: `BS-RoFormer SW`, 6 parts with clearly less bleed (about 2 dB better than Demucs in our tests). Its 700 MB of weights are downloaded and checked when first chosen; their author has not published a license, so clear that up before any commercial use.
  - Also supports `htdemucs_6s` (**Vocals, Guitar, Bass, Drums, Piano, Other**) and `htdemucs` (4-stem fast mode).
  - Interactive DAW-style mixer with per-stem volume, **Solo / Mute**, mini waveforms, and one-click WAV export.
- **Polyphonic Pitch & MIDI Transcription (`Basic Pitch ONNX`)**
  - Transcribes every melodic stem (Vocals, Guitar, Bass, Piano, Other) into timestamped MIDI notes, then moves each start onto the attack heard in the audio.
  - Exports individual `.mid` files per instrument, with the song's real tempo, bar lines and key, so they line up in a DAW or notation program.
- **Viterbi DP Guitar & Bass Tablature Engine**
  - Dynamic programming fingering solver minimizes hand jumps and avoids unplayable chord stretches (>4 frets).
  - Detects the tuning, or choose one (**E / E♭ / D standard**, **Drop D / C / B**, **4-string / 5-string Bass**), hand-position presets (**Auto / Frets 0–5 / Frets 5–12**), and optional **1/16-note BPM grid quantization**.
- **Physics-Based Multi-Label Drum Transcription**
  - Classifies isolated drum hits into **Kick**, **Snare**, **Toms**, **Hi-Hat**, **Ride** and **Crash** by what is left after the click of each hit, with limits found anew for the drums of every song, and aligns patterns to the track's detected beats.
  - Can be run again on saved projects without re-running Demucs.
- **Full Printable Vector Sheet Music & Songsterr-Style TAB Mode**
  - Opens a full-song vector SVG score for any stem: **Treble Clef (`𝄞`)**, **Bass Clef (`𝄢`)**, **Piano Grand Staff (`𝄞 + 𝄢`)**, **5-Line Percussion Staff**, **TAB Only (Songsterr style with duration stems)**, or a **searchable Notes Table**.
  - Clean `@media print` CSS for crisp **Print / Save as PDF** output. Click any system or row to jump playback directly to that bar.
- **Word-by-Word Karaoke & Lyrics Editor (`Faster-Whisper`)**
  - Automatic vocal transcription with word-level timestamps, inline lyrics editing, and `.lrc` export.
  - *Recognize lyrics* on the Vocals part reads a saved song again with another model or language.
- **Practice & Playback Tools**
  - Synchronized multi-stem Web Audio playback, **30–150%** pitch-preserving speed control, **A–B loop**, metronome, audio output device selector (`setSinkId`), test tone, and persistent local project library.
- **Bilingual Interface (`EN | UA`)**
  - Instant **English** (default) and **Ukrainian** UI + backend progress localization, persisted in `localStorage`.

---

## Processing Pipeline

1. **Media Decode** — Extracts stereo 44.1 kHz WAV from any audio or video file using bundled FFmpeg (`imageio-ffmpeg`).
2. **Stem Separation** — Runs **BS-RoFormer** or Meta's **Demucs** (`htdemucs_6s` or `htdemucs`) via PyTorch (CUDA or CPU).
3. **Note Transcription** — Runs Spotify's **Basic Pitch** (`nmp.onnx`) via ONNX Runtime on each melodic stem.
4. **Drum & Rhythm Analysis** — Extracts BPM, downbeat alignment, and 4-piece multi-label drum hits from the isolated drum stem.
5. **Key & Chord Detection** — Estimates the key (Krumhansl-Schmuckler), and one chord per half beat from the transcribed notes, the CQT spectrum and the bass, smoothed with Viterbi.
6. **Vocal Lyrics** — Runs **Faster-Whisper** (`large-v3`, `large-v3-turbo`, `medium`, `small` or `base`; *Automatic* picks one by language and hardware) on each sung phrase, with word timestamps. With a graphics card every phrase is read three times, with more or less of the band behind the voice, and the best supported reading is kept.

---

## Requirements

- **Python 3.12** (64-bit recommended)
- **GPU (optional, strongly recommended)**: NVIDIA GPU with CUDA drivers (tested on **RTX 5070 Ti** with PyTorch CUDA 12.8 `cu128`). CPU mode is also supported.
- **Disk space**: ~2–4 GB for Python dependencies and locally cached AI models (`models_cache/`).
- **FFmpeg**: No global installation required — bundled automatically via `imageio-ffmpeg`.

---

## Quick Start (Windows)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Ludens101/StemVision.git
   cd StemVision
   ```

2. **Run the one-click setup script:**
   ```bat
   setup.bat
   ```
   This creates `.venv/`, installs PyTorch with CUDA 12.8 support (`cu128`), installs all Python dependencies from `requirements.txt`, and installs `basic-pitch` (`--no-deps` for ONNX Runtime compatibility on Python 3.12).

3. **Launch the studio:**
   ```bat
   start.bat
   ```
   Then open **http://127.0.0.1:8000** in your browser (Chrome/Edge recommended for audio output device selection).

---

## Manual Installation (Windows / Linux / macOS)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

# 1. Install PyTorch (CUDA 12.8 for RTX 50-series / modern NVIDIA GPUs;
#    replace cu128 with cpu or cu124 as needed for your hardware)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# 2. Install core dependencies
pip install -r requirements.txt

# 3. Install Basic Pitch without TensorFlow (uses ONNX Runtime backend)
pip install --no-deps basic-pitch

# 4. Run the server
python server.py
```

Open **http://127.0.0.1:8000** in your browser.

---

## Project Structure

```text
StemVision/
├── server.py            # FastAPI backend, REST API, audio/MIDI/LRC streaming & export
├── pipeline.py          # Local AI pipeline (Demucs, Basic Pitch ONNX, Faster-Whisper, Drums, Chords)
├── roformer.py          # The BS-RoFormer separation model and its download
├── lyrics.py            # Recognizes the words: finds the sung phrases, compares several readings
├── sections.py          # Suggests where verses, choruses and other sections start
├── backup.py            # Backup files: writing, checking and restoring them
├── backing.py           # Backing tracks: mixing, speed change without pitch change, metronome click
├── static/
│   └── studio/          # UI, plain HTML/CSS/JS modules, no build step
│       ├── index.html, studio.css
│       └── js/          # app (page logic), engine + worklet (audio), music (beats, spelling, fingering),
│                        # edit (changing notes), live (scrolling view), score (written score), musicxml, rhythm (triplets, swing), i18n (EN/UA texts)
├── tests/               # python -m unittest discover tests (UI tests need Edge or Chrome)
├── requirements.txt     # Python dependencies
├── setup.bat            # Windows automated environment installer
├── start.bat            # Windows server launcher
├── models_cache/        # Auto-created on first run (gitignored) — local AI weights cache
└── projects/            # Auto-created on first run (gitignored) — saved analyzed songs & stems
```

---

## Tech Stack

- **Backend**: Python 3.12, FastAPI, Uvicorn
- **AI / DSP**: PyTorch, Demucs, Spotify Basic Pitch (ONNX Runtime), Faster-Whisper, Librosa, SciPy, PrettyMIDI, SoundFile, `imageio-ffmpeg`
- **Frontend**: Vanilla HTML5 / CSS3 / JavaScript, Web Audio API (AudioWorklet), HiDPI HTML5 Canvas, Vector SVG Sheet Music

---

## Settings

Optional environment variables: `STEMVISION_PORT` (default `8000`) and `STEMVISION_PROJECTS` (folder for saved songs, default `projects/`).

---

## Privacy & Offline Operation

The server only answers this computer, and refuses requests that come from other websites.

StemVision does not send your audio files to any external cloud API. Model weights are downloaded once from Hugging Face / PyTorch Hub into `models_cache/` on first use; afterward, the entire application runs 100% locally and offline.
