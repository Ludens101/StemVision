# StemVision — Local AI Music Analysis & Sheet Music Studio

**StemVision** is a 100% local, privacy-first web studio that takes any audio or video file (MP3, WAV, FLAC, OGG, M4A, MP4, MKV, MOV) and splits it into isolated instrument stems while generating synchronized **musical staff scores**, **Viterbi-optimized guitar/bass TABs**, **drum notation**, **chords**, **MIDI exports**, and **word-by-word karaoke lyrics**.

All neural models run locally on your machine (NVIDIA CUDA GPU or CPU) and are cached in `models_cache/` for completely offline use after the first run.

---

## Features

- **6-Stem Neural Separation (`Demucs`)**
  - Supports `htdemucs_6s` (**Vocals, Guitar, Bass, Drums, Piano, Other**) and `htdemucs` (4-stem fast mode).
  - Interactive DAW-style mixer with per-stem volume, **Solo / Mute**, mini waveforms, and one-click WAV export.
- **Polyphonic Pitch & MIDI Transcription (`Basic Pitch ONNX`)**
  - Transcribes every melodic stem (Vocals, Guitar, Bass, Piano, Other) into timestamped MIDI notes.
  - Exports individual `.mid` files per instrument.
- **Viterbi DP Guitar & Bass Tablature Engine**
  - Dynamic programming fingering solver minimizes hand jumps and avoids unplayable chord stretches (>4 frets).
  - Supports multiple tunings (**Standard E**, **Drop D**, **Eb Standard**, **Drop C**, **4-string / 5-string Bass**), hand-position presets (**Auto / Frets 0–5 / Frets 5–12**), and optional **1/16-note BPM grid quantization**.
- **Physics-Based Multi-Label Drum Transcription**
  - Classifies isolated drum hits into **Kick**, **Snare**, **Toms**, and **Hi-Hat / Crash** using multi-band spectral ratios and aligns patterns to the track's detected **4/4 BPM grid** (`first_beat`).
  - Supports instant **Re-analyze Drums** on saved projects without re-running Demucs.
- **Full Printable Vector Sheet Music & Songsterr-Style TAB Mode**
  - Opens a full-song vector SVG score for any stem: **Treble Clef (`𝄞`)**, **Bass Clef (`𝄢`)**, **Piano Grand Staff (`𝄞 + 𝄢`)**, **5-Line Percussion Staff**, **TAB Only (Songsterr style with duration stems)**, or a **searchable Notes Table**.
  - Clean `@media print` CSS for crisp **Print / Save as PDF** output. Click any system or row to jump playback directly to that bar.
- **Word-by-Word Karaoke & Lyrics Editor (`Faster-Whisper`)**
  - Automatic vocal transcription with word-level timestamps, inline lyrics editing, and `.lrc` export.
- **Practice & Playback Tools**
  - Synchronized multi-stem Web Audio playback, **0.5× – 1.25×** speed control, **A–B loop**, audio output device selector (`setSinkId`), test tone, and persistent local project library.
- **Bilingual Interface (`EN | UA`)**
  - Instant **English** (default) and **Ukrainian** UI + backend progress localization, persisted in `localStorage`.

---

## Processing Pipeline

1. **Media Decode** — Extracts stereo 44.1 kHz WAV from any audio or video file using bundled FFmpeg (`imageio-ffmpeg`).
2. **Stem Separation** — Runs Meta's **Demucs** (`htdemucs_6s` or `htdemucs`) via PyTorch (CUDA or CPU).
3. **Note Transcription** — Runs Spotify's **Basic Pitch** (`nmp.onnx`) via ONNX Runtime on each melodic stem.
4. **Drum & Rhythm Analysis** — Extracts BPM, downbeat alignment, and 4-piece multi-label drum hits from the isolated drum stem.
5. **Key & Chord Detection** — Estimates musical key (Krumhansl-Schmuckler) and time-aligned chord timeline via CQT chroma templates.
6. **Vocal Lyrics** — Runs **Faster-Whisper** (`small`, `medium`, `large-v3-turbo`, or `base`) on the isolated vocal stem with word timestamps.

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
├── static/
│   └── index.html       # Single-file Studio UI (DAW mixer, Canvas renderers, Viterbi TABs, SVG Sheet Music, EN/UA i18n)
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
- **Frontend**: Vanilla HTML5 / CSS3 / JavaScript, Web Audio API, HiDPI HTML5 Canvas, Vector SVG Sheet Music

---

## Privacy & Offline Operation

StemVision does not send your audio files to any external cloud API. Model weights are downloaded once from Hugging Face / PyTorch Hub into `models_cache/` on first use; afterward, the entire application runs 100% locally and offline.
