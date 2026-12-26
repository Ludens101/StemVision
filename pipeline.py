"""
StemVision v2 — Local AI Audio Analysis Pipeline
100% local execution (no cloud APIs):
  1. FFmpeg decode (audio or video -> 44.1 kHz stereo WAV)
  2. BS-RoFormer or Demucs (htdemucs_6s / htdemucs) -> 6 or 4 studio-quality stems
  3. Basic Pitch (ONNX) -> polyphonic notes & MIDI for Guitar, Bass, Piano, Vocals
  4. Faster-Whisper -> word-level & line-level karaoke lyrics from clean vocals
  5. Clean-stem Drum Transcription (Kick/Snare/Toms/Hi-Hat/Ride/Crash) + Chords + BPM + Key
"""

import inspect
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent
MODELS_CACHE = BASE_DIR / "models_cache"
MODELS_CACHE.mkdir(parents=True, exist_ok=True)

# Keep all downloaded weights neatly inside the project folder on H:
os.environ.setdefault("TORCH_HOME", str(MODELS_CACHE / "torch"))
os.environ.setdefault("HF_HOME", str(MODELS_CACHE / "huggingface"))
os.environ.setdefault("XDG_CACHE_HOME", str(MODELS_CACHE / "xdg"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Register NVIDIA CUDA DLL paths from venv so CTranslate2 / ONNX / PyTorch find them on Windows
def _register_cuda_dlls():
    if os.name != "nt":
        return
    venv_site = BASE_DIR / ".venv" / "Lib" / "site-packages"
    candidates = [
        venv_site / "torch" / "lib",
        venv_site / "nvidia" / "cublas" / "bin",
        venv_site / "nvidia" / "cudnn" / "bin",
        venv_site / "nvidia" / "cuda_runtime" / "bin",
    ]
    for p in candidates:
        if p.exists():
            try:
                os.add_dll_directory(str(p))
            except Exception:
                pass
            os.environ["PATH"] = str(p) + os.pathsep + os.environ.get("PATH", "")

_register_cuda_dlls()

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

def midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"

def write_json_atomic(path: Path, data: Dict):
    """Write next to the target and swap it in, so a crash never leaves a truncated analysis.json."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)

def format_lrc(lines: List[Dict]) -> str:
    out = []
    for ln in lines:
        cs = max(0, round(float(ln.get("start", 0)) * 100))  # whole centiseconds, so 59.999 never prints as :60.00
        text = " ".join(str(ln.get("text", "")).split())
        out.append(f"[{cs // 6000:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}] {text}")
    return "\n".join(out)

def get_ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()

def get_hardware_info() -> Dict:
    info = {
        "cuda_available": False,
        "device_name": "CPU",
        "vram_gb": 0.0,
        "torch_version": "unknown",
        "basic_pitch_available": False,
        "faster_whisper_available": False,
    }
    try:
        import torch
        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_gb"] = round(props.total_memory / (1024 ** 3), 1)
    except Exception:
        pass
    try:
        import basic_pitch  # noqa: F401
        info["basic_pitch_available"] = True
    except Exception:
        pass
    try:
        import faster_whisper  # noqa: F401
        info["faster_whisper_available"] = True
    except Exception:
        pass
    return info


# =============================================================================
# STAGE 1: FFMPEG AUDIO / VIDEO DECODING
# =============================================================================
def decode_to_wav(input_path: Path, output_wav: Path, sr: int = 44100) -> float:
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y",
        "-i", str(input_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sr),
        "-ac", "2",
        str(output_wav),
    ]
    # FFmpeg prints file tags as UTF-8; the Windows locale codec (e.g. cp1251) cannot decode all of them
    res = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace"
    )
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg decode failed: {res.stderr[-500:]}")
    info = sf.info(str(output_wav))
    return float(info.duration)

def stem_file(stems_dir: Path, name: str) -> Path:
    """The saved audio of one part: FLAC, or WAV in songs from before that."""
    flac = stems_dir / f"{name}.flac"
    return flac if flac.exists() else stems_dir / f"{name}.wav"


def shrink_stem(stems_dir: Path, name: str) -> int:
    """
    Turns the WAV of one part into a FLAC with exactly the same samples and removes the MP3 copy.
    The old files go only after the new one was read back and compared. Returns the bytes freed.
    """
    wav, flac, part, mp3 = (stems_dir / f"{name}{end}" for end in (".wav", ".flac", ".flac.part", ".mp3"))
    old = [f for f in (wav, mp3) if f.exists()]
    before = sum(f.stat().st_size for f in old)
    if wav.exists():
        if sf.info(str(wav)).subtype != "PCM_16":
            return 0
        audio, sr = sf.read(str(wav), dtype="int16", always_2d=True)
        try:
            sf.write(str(part), audio, sr, subtype="PCM_16", format="FLAC")
            check, check_sr = sf.read(str(part), dtype="int16", always_2d=True)
            if check_sr != sr or not np.array_equal(audio, check):
                raise RuntimeError(f"The smaller copy of {wav.name} is not identical, so the original was kept")
            os.replace(part, flac)
        finally:
            part.unlink(missing_ok=True)
        before -= flac.stat().st_size
    elif not flac.exists():
        return 0  # the MP3 is all there is
    for f in old:
        f.unlink()
    return before


def compute_waveform_peaks(audio: np.ndarray, num_bins: int = 600) -> List[float]:
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    n = len(mono)
    if n == 0:
        return [0.0] * num_bins
    step = max(1, n // num_bins)
    peaks = []
    for i in range(num_bins):
        s = i * step
        e = min(n, s + step)
        if s >= n:
            peaks.append(0.0)
        else:
            peaks.append(round(float(np.max(np.abs(mono[s:e]))), 4))
    return peaks


# =============================================================================
# STAGE 2: DEMUCS LOCAL STEM SEPARATION (GPU RTX / CPU)
# =============================================================================
_DEMUCS_CACHE = {}

SEPARATORS = ("bs_roformer", "htdemucs_6s", "htdemucs")


def _separate_roformer(
    audio: np.ndarray, use_gpu: bool, progress: Callable[[float, str], None], uk: bool
) -> Tuple[List[str], np.ndarray, int]:
    import torch
    import roformer

    device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
    if not roformer.is_downloaded(MODELS_CACHE):
        def _loading(share: float):
            mb = round(share * roformer.SIZE / 1e6)
            progress(8 + 10 * share, f"Завантаження моделі найкращої якості, {mb} з 700 МБ (лише один раз)..."
                     if uk else f"Downloading the best quality model, {mb} of 700 MB (only once)...")

        try:
            roformer.download(MODELS_CACHE, _loading)
        except OSError as e:
            raise RuntimeError(
                f"Не вдалося завантажити модель найкращої якості. Спробуйте ще раз або виберіть швидкий варіант. ({e})"
                if uk else f"The best quality model could not be downloaded. Try again, or choose the fast option. ({e})") from e
    message = (f"BS-RoFormer розділяє трек на {len(roformer.STEMS)} партій ({device.upper()})..."
               if uk else f"BS-RoFormer separating track into {len(roformer.STEMS)} stems ({device.upper()})...")
    progress(19, message)
    if "bs_roformer" not in _DEMUCS_CACHE:
        _DEMUCS_CACHE["bs_roformer"] = roformer.load(roformer.weights_path(MODELS_CACHE))
    model = _DEMUCS_CACHE["bs_roformer"].to(device)
    try:
        parts = roformer.separate(model, torch.from_numpy(audio.T.copy()), device, lambda share: progress(20 + 22 * share, message))
    finally:
        model.to("cpu")  # leave the graphics memory to the next steps
        if device == "cuda":
            torch.cuda.empty_cache()
    return list(roformer.STEMS), parts.numpy(), roformer.SAMPLE_RATE


def separate_stems(
    wav_path: Path,
    stems_dir: Path,
    model_name: str = "htdemucs_6s",
    use_gpu: bool = True,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    ui_lang: str = "en",
) -> Tuple[List[str], Dict[str, List[float]], Dict[str, float]]:
    """Splits the song (44.1 kHz stereo) and saves each part. Returns the parts, their waveforms and their levels."""
    uk = (ui_lang == "uk")
    if model_name == "bs_roformer":
        audio, _ = sf.read(str(wav_path), dtype="float32", always_2d=True)
        stem_names, sources, sr = _separate_roformer(audio, use_gpu, progress_cb or (lambda pct, msg: None), uk)
    else:
        stem_names, sources, sr = _separate_demucs(wav_path, model_name, use_gpu, progress_cb, uk)

    stems_dir.mkdir(parents=True, exist_ok=True)
    waveforms: Dict[str, List[float]] = {}
    rms_db: Dict[str, float] = {}
    for idx, name in enumerate(stem_names):
        if progress_cb:
            progress_cb(
                42 + (idx / len(stem_names)) * 10,
                f"Збереження партії «{name}»..."
                if uk else f"Saving stem '{name}'..."
            )
        stem_audio = np.clip(sources[idx].T, -1.0, 1.0)  # (N, 2)
        rms = float(np.sqrt(np.mean(stem_audio ** 2)) + 1e-9)
        rms_db[name] = round(20.0 * math.log10(rms), 1)
        waveforms[name] = compute_waveform_peaks(stem_audio, 600)

        sf.write(str(stems_dir / f"{name}.flac"), stem_audio, sr, subtype="PCM_16")
    return stem_names, waveforms, rms_db


def _separate_demucs(
    wav_path: Path, model_name: str, use_gpu: bool, progress_cb: Optional[Callable[[float, str], None]], uk: bool
) -> Tuple[List[str], np.ndarray, int]:
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
    if progress_cb:
        progress_cb(
            12,
            f"Завантаження моделі Demucs ({model_name}) на {device.upper()}..."
            if uk else f"Loading Demucs model ({model_name}) on {device.upper()}..."
        )

    if model_name not in _DEMUCS_CACHE:
        model = get_model(model_name)
        model.eval()
        _DEMUCS_CACHE[model_name] = model
    model = _DEMUCS_CACHE[model_name]
    model.to(device)

    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    # Resample only if needed (decode_to_wav already produces 44100)
    if sr != model.samplerate:
        import librosa
        audio = np.stack([
            librosa.resample(audio[:, ch], orig_sr=sr, target_sr=model.samplerate)
            for ch in range(audio.shape[1])
        ], axis=1)
        sr = model.samplerate

    wav_t = torch.from_numpy(audio.T)  # (2, N)
    ref = wav_t.mean(0)
    mean = ref.mean()
    std = ref.std() + 1e-8
    wav_norm = (wav_t - mean) / std

    if progress_cb:
        progress_cb(
            20,
            f"Demucs розділяє трек на {len(model.sources)} партій ({device.upper()})..."
            if uk else f"Demucs separating track into {len(model.sources)} stems ({device.upper()})..."
        )

    # Report real progress per audio segment. progress_cb may raise to cancel the job.
    # (Older Demucs releases have no callback; there the bar simply waits at 20%.)
    extra = {}
    if progress_cb and "callback" in inspect.signature(apply_model).parameters:
        sep_msg = (
            f"Demucs розділяє трек на {len(model.sources)} партій ({device.upper()})..."
            if uk else f"Demucs separating track into {len(model.sources)} stems ({device.upper()})..."
        )

        def _on_segment(d: Dict):
            if d.get("state") == "end":
                done = d.get("segment_offset", 0) / max(1, d.get("audio_length", 1))
                progress_cb(20 + 22 * min(1.0, done), sep_msg)

        extra["callback"] = _on_segment

    with torch.no_grad():
        sources = apply_model(
            model,
            wav_norm[None].to(device),
            device=device,
            shifts=1,
            split=True,
            overlap=0.25,
            progress=False,
            **extra,
        )[0]  # (S, 2, N)

    sources = sources * std + mean
    sources_np = sources.cpu().numpy()
    if device == "cuda":
        torch.cuda.empty_cache()
    return list(model.sources), sources_np, sr


# =============================================================================
# STAGE 3: POLYPHONIC NOTE & MIDI TRANSCRIPTION (BASIC PITCH ONNX + FALLBACK)
# =============================================================================
# (stem, lowest note, highest note, General MIDI program)
MELODIC_SPECS = [
    ("guitar", 35, 88, 29),  # Electric Guitar (overdriven), down to B1 so drop tunings keep their low notes
    ("bass",   23, 60, 33),  # Electric Bass, down to the low B of a 5-string
    ("vocals", 45, 88, 52),  # Choir/Voice
    ("piano",  21, 108, 0),  # Acoustic Piano
    ("other",  36, 96, 80),  # Synth/Other
]
# piece -> (General MIDI drum note, length in seconds, velocity)
DRUM_MIDI = {"kick": (36, 0.08, 110), "snare": (38, 0.08, 105), "toms": (45, 0.10, 95), "hihat": (42, 0.05, 80),
             "ride": (51, 0.10, 80), "crash": (49, 0.30, 100)}
MIDI_PPQ = 480


def full_beats(data: Dict) -> List[float]:
    """The song's beats, continued at the same pace to its very start and a little past its end."""
    bpm = data.get("bpm") or 0
    step = 60.0 / (bpm if bpm > 40 else 120.0)
    end = float(data.get("duration") or 0) + 2 * step
    beats = [float(t) for t in data.get("beats") or []]
    if len(beats) < 9:  # analyzed before beats were stored
        first = float(data.get("first_beat") or 0)
        beats = [first + i * step for i in range(int(end / step) + 1)]
    gaps = np.diff(beats)
    head, tail = float(np.median(gaps[:8])), float(np.median(gaps[-8:]))
    while beats[0] - head >= 0:
        beats.insert(0, beats[0] - head)
    while beats[-1] < end:
        beats.append(beats[-1] + tail)
    return beats


def _midi_time_map(data: Dict, per_bar: int, downbeat: Optional[float]) -> Tuple[List[float], List[int], int]:
    """
    Pins song time to MIDI ticks, one point per beat, so bars in the file are bars of the song while
    every note still sounds at its real time. Returns (times, ticks, beats in the bar before `downbeat`).
    """
    beats = full_beats(data)
    head = float(np.median(np.diff(beats[:9])))

    # First bar line at or after the start of the song
    one = int(np.argmin(np.abs(np.array(beats) - downbeat))) if downbeat is not None else 0
    beats = beats[one % per_bar:]
    # What comes before it becomes a short pickup bar, or is absorbed by the first beat if tiny
    pickup = round(beats[0] / head)
    if pickup == 0:
        beats[0] = 0.0
        return beats, [i * MIDI_PPQ for i in range(len(beats))], 0
    return [0.0] + beats, [0] + [(pickup + i) * MIDI_PPQ for i in range(len(beats))], pickup


def _midi_key(name: str) -> Optional[str]:
    m = re.fullmatch(r"([A-G]#?) (major|minor)", name or "")
    if not m:
        return None
    if m[2] == "major":
        return {"A#": "Bb", "D#": "Eb", "G#": "Ab", "C#": "Db"}.get(m[1], m[1])
    return {"A#": "Bb"}.get(m[1], m[1]) + "m"


def transposed_key(name: str, semitones: int) -> str:
    """'F# minor' two semitones up -> 'G# minor'"""
    root, _, mode = name.partition(" ")
    return f"{NOTE_NAMES[(NOTE_NAMES.index(root) + semitones) % 12]} {mode}" if root in NOTE_NAMES else name


def build_midi(data: Dict, stem: str, per_bar: int = 4, downbeat: Optional[float] = None, transpose: int = 0):
    """One part of an analysis as a MIDI file with the song's own tempo, bars and key."""
    import mido

    times, ticks, pickup = _midi_time_map(data, per_bar, downbeat)
    mid = mido.MidiFile(type=1, ticks_per_beat=MIDI_PPQ)

    # (tick, order at the same tick, message)
    meta = [(0, 0, mido.MetaMessage("time_signature", numerator=pickup or per_bar, denominator=4))]
    if pickup and pickup != per_bar:
        meta.append((ticks[1], 0, mido.MetaMessage("time_signature", numerator=per_bar, denominator=4)))
    key = _midi_key(transposed_key(data.get("key", ""), transpose))
    if key:
        meta.append((0, 1, mido.MetaMessage("key_signature", key=key)))
    last = None
    for i in range(len(times) - 1):
        tempo = round((times[i + 1] - times[i]) * 1e6 * MIDI_PPQ / (ticks[i + 1] - ticks[i]))
        if tempo != last:
            meta.append((ticks[i], 2, mido.MetaMessage("set_tempo", tempo=tempo)))
            last = tempo

    if stem == "drums":
        channel, program = 9, 0
        notes = [
            {"midi": note, "start": t, "end": t + length, "velocity": velocity}
            for piece, (note, length, velocity) in DRUM_MIDI.items()
            for t in (data.get("drums") or {}).get(piece, [])
        ]
    else:
        channel, program = 0, next((spec[3] for spec in MELODIC_SPECS if spec[0] == stem), 0)
        notes = (data.get("notes") or {}).get(stem) or []

    spans: List[List[int]] = []  # start tick, end tick, pitch, velocity
    sounding: Dict[int, List[int]] = {}
    for n in sorted(notes, key=lambda x: x["start"]):
        start = max(0.0, float(n["start"]))
        t0, t1 = (int(round(float(x))) for x in np.interp([start, max(start + 0.04, float(n["end"]))], times, ticks))
        pitch = max(0, min(127, int(n["midi"]) + (0 if stem == "drums" else transpose)))
        before = sounding.get(pitch)
        if before and before[0] == t0:
            before[1] = max(before[1], t1)
            continue
        if before:  # a new strike ends the same note still sounding, or its note-off would cut the new one
            before[1] = min(before[1], t0)
        span = [t0, max(t0 + 1, t1), pitch, max(20, min(127, int(n.get("velocity", 90))))]
        spans.append(span)
        sounding[pitch] = span
    events = [(0, 0, mido.Message("program_change", channel=channel, program=program))]
    for t0, t1, pitch, velocity in spans:
        events.append((t0, 2, mido.Message("note_on", channel=channel, note=pitch, velocity=velocity)))
        events.append((t1, 1, mido.Message("note_off", channel=channel, note=pitch, velocity=0)))

    for name, items in (("Tempo", meta), (stem.capitalize(), events)):
        track = mido.MidiTrack([mido.MetaMessage("track_name", name=name)])
        now = 0
        for tick, _, msg in sorted(items, key=lambda e: e[:2]):
            track.append(msg.copy(time=tick - now))
            now = tick
        mid.tracks.append(track)
    return mid


def write_midi_files(project_dir: Path, data: Dict) -> List[str]:
    """Rewrites the midi folder from the analysis. Returns the parts that have a file."""
    midi_dir = project_dir / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for stem in data["stems"]:
        has_notes = any((data.get("drums") or {}).values()) if stem == "drums" else bool(data["notes"].get(stem))
        path = midi_dir / f"{stem}.mid"
        if has_notes:
            build_midi(data, stem).save(str(path))
            written.append(stem)
        else:
            path.unlink(missing_ok=True)
    return sorted(written)


def sharpen_starts(notes: List[Dict], y: np.ndarray, sr: int = 22050) -> List[Dict]:
    """
    Moves the start of each note onto the attack heard in the audio, if there is one close by. The transcriber
    is off by some 30 ms, which is most of the difference between a sixteenth and a triplet.
    Such notes get "sharp": how clearly the attack stands out (1 is typical, 3 and more is very clear).
    """
    import librosa
    from scipy.ndimage import median_filter, uniform_filter1d

    hop, fft = 128, 512
    if not notes or len(y) < sr // 2:
        return notes
    level = np.abs(librosa.stft(y, n_fft=fft, hop_length=hop))
    level = np.log1p(100 * level / (np.percentile(level, 99) + 1e-9))
    rise = np.pad(np.maximum(0, level[:, 2:] - level[:, :-2]).mean(axis=0), 1)
    rise = np.maximum(0, rise - median_filter(rise, 81))
    rise /= np.sqrt(uniform_filter1d(rise ** 2, 345)) + 1e-6  # against the loudness of the last seconds
    times = np.arange(len(rise)) * hop / sr
    out = []
    for n in notes:
        a, b = np.searchsorted(times, (n["start"] - 0.075, n["start"] + 0.035))
        if b - a > 2:
            # The transcriber is rather late than early
            i = a + int((rise[a:b] * np.exp(-0.5 * ((times[a:b] - n["start"] + 0.015) / 0.04) ** 2)).argmax())
            if rise[i] > 1:
                start = round(float(times[i]), 3)
                n = {**n, "start": start, "end": max(n["end"], round(start + 0.05, 3)), "sharp": round(float(rise[i]), 1)}
        out.append(n)
    out.sort(key=lambda n: (n["start"], n["midi"]))
    return out


def transcribe_stem_notes(
    wav_path: Path,
    stem_role: str,
    min_midi: int,
    max_midi: int,
) -> Tuple[List[Dict], str]:
    """
    Transcribes a clean isolated stem to polyphonic notes.
    Uses Spotify Basic Pitch (ONNX) when installed; falls back to librosa pYIN/CQT.
    """
    min_freq = float(440.0 * (2.0 ** ((min_midi - 69) / 12.0)))
    max_freq = float(440.0 * (2.0 ** ((max_midi - 69) / 12.0)))

    # 1) Try Basic Pitch ONNX
    try:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import predict

        onnx_path = Path(str(ICASSP_2022_MODEL_PATH))
        if onnx_path.is_dir():
            # Locate nmp.onnx next to saved_model directory
            candidate = onnx_path.parent / "nmp.onnx"
            if candidate.exists():
                onnx_path = candidate

        onset_th = 0.50 if stem_role in ("guitar", "piano") else 0.45
        frame_th = 0.35 if stem_role in ("guitar", "piano") else 0.30
        min_note_len = 80.0 if stem_role == "bass" else 65.0

        _, midi_data, note_events = predict(
            str(wav_path),
            model_or_model_path=str(onnx_path),
            onset_threshold=onset_th,
            frame_threshold=frame_th,
            minimum_note_length=min_note_len,
            minimum_frequency=min_freq,
            maximum_frequency=max_freq,
            melodia_trick=(stem_role in ("vocals", "bass")),
        )

        notes: List[Dict] = []
        for start_s, end_s, pitch, amp, _ in note_events:
            m = int(pitch)
            if min_midi <= m <= max_midi and (end_s - start_s) >= 0.05:
                notes.append({
                    "midi": m,
                    "note": midi_to_name(m),
                    "start": round(float(start_s), 3),
                    "end": round(float(end_s), 3),
                    "velocity": int(max(30, min(127, round(float(amp) * 127)))),
                })

        notes.sort(key=lambda x: (x["start"], x["midi"]))
        # Keep monophonic bass & vocals clean by preferring strongest simultaneous note
        if stem_role in ("bass", "vocals") and len(notes) > 1:
            cleaned = []
            for ev in notes:
                if cleaned and ev["start"] < cleaned[-1]["end"] - 0.02:
                    if ev["velocity"] > cleaned[-1]["velocity"]:
                        cleaned[-1] = ev
                else:
                    cleaned.append(ev)
            notes = cleaned

        return notes, "basic-pitch-onnx"
    except Exception as e:
        print(f"[Basic Pitch fallback for {stem_role}]: {e}")

    # 2) Fallback: clean-stem librosa pYIN (monophonic) or CQT peaks (polyphonic)
    import librosa
    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    notes = []
    if stem_role in ("vocals", "bass"):
        f0, voiced_flag, voiced_prob = librosa.pyin(
            y, fmin=min_freq, fmax=max_freq, sr=sr, hop_length=512
        )
        times = librosa.times_like(f0, sr=sr, hop_length=512)
        cur = None
        for t, freq, voiced, prob in zip(times, f0, voiced_flag, voiced_prob):
            if voiced and not np.isnan(freq) and prob > 0.25:
                m = int(round(69 + 12 * math.log2(freq / 440.0)))
                if min_midi <= m <= max_midi:
                    if cur and cur["midi"] == m and (t - cur["end"]) < 0.12:
                        cur["end"] = float(t) + 0.025
                    else:
                        if cur and (cur["end"] - cur["start"]) >= 0.06:
                            notes.append(cur)
                        cur = {"midi": m, "note": midi_to_name(m), "start": float(t), "end": float(t) + 0.04, "velocity": int(min(127, max(45, prob * 115)))}
        if cur and (cur["end"] - cur["start"]) >= 0.06:
            notes.append(cur)
    else:
        cqt = np.abs(librosa.cqt(y, sr=sr, hop_length=512, fmin=librosa.midi_to_hz(min_midi), n_bins=max_midi - min_midi + 1))
        times = librosa.times_like(cqt, sr=sr, hop_length=512)
        thresh = np.percentile(cqt, 92)
        active = {}
        for ti, t in enumerate(times):
            col = cqt[:, ti]
            peaks = np.where((col > thresh) & (col >= np.roll(col, 1)) & (col >= np.roll(col, -1)))[0]
            top = peaks[np.argsort(col[peaks])[::-1][:3]]
            now_set = {int(min_midi + b) for b in top}
            for m in list(active.keys()):
                if m in now_set:
                    active[m]["end"] = float(t) + 0.03
                    now_set.discard(m)
                else:
                    ev = active.pop(m)
                    if ev["end"] - ev["start"] >= 0.08:
                        notes.append(ev)
            for m in now_set:
                active[m] = {"midi": m, "note": midi_to_name(m), "start": float(t), "end": float(t) + 0.04, "velocity": 90}
        for ev in active.values():
            if ev["end"] - ev["start"] >= 0.08:
                notes.append(ev)
        notes.sort(key=lambda x: (x["start"], x["midi"]))

    for ev in notes:
        ev["start"] = round(ev["start"], 3)
        ev["end"] = round(ev["end"], 3)
    return notes, "librosa-fallback"


# =============================================================================
# STAGE 4: FASTER-WHISPER AUTOMATIC WORD-LEVEL LYRICS FROM CLEAN VOCALS
# =============================================================================
_WHISPER_CACHE = {}

def transcribe_lyrics_whisper(
    vocals_wav: Path,
    lrc_out: Path,
    model_size: str = "small",
    language: Optional[str] = None,
    use_gpu: bool = True,
) -> Tuple[List[Dict], str]:
    from faster_whisper import WhisperModel
    import torch

    lang_arg = None if (not language or language == "auto") else language
    want_cuda = use_gpu and torch.cuda.is_available()

    def _load_whisper(dev: str):
        key = (model_size, dev)
        if key not in _WHISPER_CACHE:
            ctype = "float16" if dev == "cuda" else "int8"
            _WHISPER_CACHE[key] = WhisperModel(
                model_size,
                device=dev,
                compute_type=ctype,
                download_root=str(MODELS_CACHE / "whisper"),
            )
        return _WHISPER_CACHE[key]

    def _run_model(model):
        import librosa
        # Load 16 kHz mono float32 numpy array directly (bypasses PyAV metadata_errors incompatibility)
        vox_16k, _ = librosa.load(str(vocals_wav), sr=16000, mono=True)
        vox_16k = np.asarray(vox_16k, dtype=np.float32)
        segments, info = model.transcribe(
            vox_16k,
            language=lang_arg,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350},
            condition_on_previous_text=False,
        )
        lines = []
        for seg in segments:
            txt = seg.text.strip()
            if not txt:
                continue
            words = []
            if seg.words:
                for w in seg.words:
                    wt = w.word.strip()
                    if wt:
                        words.append({
                            "start": round(float(w.start), 3),
                            "end": round(float(w.end), 3),
                            "word": wt,
                        })
            lines.append({
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": txt,
                "words": words,
            })
        return lines, getattr(info, "language", "unknown")

    # Try GPU first; if CTranslate2 lacks a CUDA DLL on Windows, seamlessly fall back to CPU int8
    if want_cuda:
        try:
            model = _load_whisper("cuda")
            lines, detected_lang = _run_model(model)
        except Exception as e:
            print(f"[Whisper CUDA fallback -> CPU int8]: {e}")
            model = _load_whisper("cpu")
            lines, detected_lang = _run_model(model)
    else:
        model = _load_whisper("cpu")
        lines, detected_lang = _run_model(model)

    lrc_out.write_text(format_lrc(lines), encoding="utf-8")
    return lines, detected_lang


# =============================================================================
# STAGE 5: CLEAN-STEM DRUM TRANSCRIPTION, BPM, KEY & CHORDS
# =============================================================================
def track_beats(y: np.ndarray, sr: int, hop: int) -> Tuple[float, List[float]]:
    """
    Returns (bpm, beat times). The times are what bar lines must be drawn from: one BPM number for
    a whole song drifts off a real performance within a minute.
    """
    import librosa

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    _, frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop)
    beats = np.atleast_1d(librosa.frames_to_time(frames, sr=sr, hop_length=hop)).astype(float)
    if len(beats) < 2:
        return 0.0, []
    bpm = 60.0 / float(np.median(np.diff(beats)))
    if bpm < 70:
        bpm *= 2.0
        beats = np.sort(np.concatenate([beats, (beats[1:] + beats[:-1]) / 2]))
    return bpm, [round(float(t), 3) for t in beats]


def find_cymbals(S: np.ndarray, freqs: np.ndarray, sr: int, hop: int, onsets: List[int], drums: List[float]) -> Dict[str, List[float]]:
    """
    Tells hi-hat, ride and crash apart by what is left once the click of a hit has faded.
      crash: the floor between hits jumps up and stays there for a good half second
      ride:  hits inside a band that keeps ringing (also a crash or open hi-hat played like that)
      hihat: dies away. One that falls on a kick, snare or tom counts only near hi-hats heard alone,
             because the click of the drum itself reaches just as high.
    S: magnitude spectrogram; onsets: frames of all hits; drums: times of the kick, snare and toms.
    """
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    band = (freqs >= 5500) & (freqs < 15000)
    level = uniform_filter1d(10 * np.log10((S[band] ** 2).mean(axis=0) + 1e-9), 3)
    top, n = float(np.percentile(level, 99.5)), len(level)
    found: Dict[str, List[float]] = {"hihat": [], "ride": [], "crash": []}
    if top < -40 or n < 20:
        return found
    level = level - top

    def _frames(seconds: float) -> int:
        return int(round(seconds * sr / hop))

    def _part(i: int, start: float, stop: float) -> np.ndarray:
        a = min(n - 1, max(0, i + _frames(start)))
        return level[a:max(a + 1, min(n, i + _frames(stop) + 1))]

    # Small bumps in a ringing band are hits too, though the drums as a whole hardly show them
    rise = np.pad(level[4:] - level[:-4], 2)
    peaks = np.flatnonzero((rise >= 3) & (rise == maximum_filter1d(rise, 2 * _frames(0.045) + 1)) & (np.roll(level, -4) > -30))
    known = np.array(sorted(onsets) or [-n])
    extra = [int(i) for i in peaks if np.abs(known - i).min() > _frames(0.05)]
    beaten = np.array(sorted(drums) or [-9.0])

    hits = []
    frames = sorted([*onsets, *extra])
    for i, following in zip(frames, [*frames[1:], n]):
        gap = (following - i) * hop / sr
        before = float(np.median(_part(i, -0.06, -0.015)))
        peak = float(_part(i, 0, 0.045).max())
        tail = float(np.median(_part(i, *((0.13, 0.21) if gap > 0.23 else (max(0.05, gap * 0.55), max(0.07, gap - 0.02))))))
        floor_before, floor, floor_late = (
            float(np.percentile(_part(i, *w), 10)) for w in ((-0.42, -0.02), (0.1, 0.42), (0.32, 0.6)))
        time = round(i * hop / sr, 3)
        on_drum = bool(np.abs(beaten - time).min() < 0.035)
        kind = None
        if floor - floor_before >= 7 and floor_late - floor_before >= 6 and floor > (-23 if on_drum else -28) and peak - before >= 6:
            kind = "crash"
        elif min(floor, floor_before) > -25:
            if tail - before >= 0.8 or (not on_drum and peak - before >= 3):
                kind = "ride"
        elif peak > -30 and peak - before >= 6:
            kind = "maybe" if on_drum else "hihat"
        if kind:
            hits.append([time, kind, tail])

    for j, (time, kind, tail) in enumerate(hits):
        ringing = [h[2] for h in hits[j + 1:j + 9] if h[1] == "ride" and h[0] - time < 3]
        if kind == "crash" and len(ringing) >= 3 and tail < np.median(ringing) + 1.5:
            hits[j][1] = "ride"  # no louder than the ringing hits it opens
    alone = np.array([h[0] for h in hits if h[1] == "hihat"])
    apart = {"crash": 0.25, "ride": 0.09, "hihat": 0.075}
    for time, kind, _ in hits:
        if kind == "maybe":
            if (np.abs(alone - time) < 3).sum() < 3:
                continue
            kind = "hihat"
        if all(not found[k] or time - found[k][-1] >= (apart[kind] if k == kind else 0.05) for k in found):
            found[kind].append(time)
    return found


def _valley(values: np.ndarray, low: float, high: float, default: float) -> float:
    """The emptiest place between two heaps of values, looked for from low to high. default when there is only one heap."""
    if len(values) < 12:
        return default
    count, edges = np.histogram(np.clip(values, low - 12, high + 12), np.arange(low - 12, high + 13, 1.0))
    count = np.convolve(count, [0.1, 0.2, 0.4, 0.2, 0.1], "same")
    middle = (edges[:-1] + edges[1:]) / 2
    depth = np.full(len(count), -1.0)
    for i in np.flatnonzero((middle >= low) & (middle <= high)):
        smaller = min(count[:i + 1].max(), count[i:].max())
        if smaller >= max(1.2, 0.02 * len(values)):
            depth[i] = 1 - count[i] / smaller
    if depth.max() < 0.5:
        return default
    return float(np.median(middle[depth >= depth.max() - 0.02]))


def _low_tones(y: np.ndarray, sr: int, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spectrum below 1.4 kHz (dB) just after the click of each hit and just before the hit: frequencies, after, before."""
    from scipy.signal import resample_poly

    low, rate, size = resample_poly(y, 1, 16), sr / 16, 1024

    def _level(start: float, stop: float) -> np.ndarray:
        part = low[max(0, int(start * rate)):max(0, int(stop * rate))]
        if len(part) <= 8:
            return np.full(size // 2 + 1, -120.0)
        return 20 * np.log10(np.abs(np.fft.rfft(part * np.hanning(len(part)), size)) / len(part) * 2 + 1e-6)

    following = np.append(times[1:], len(y) / sr)
    after = [_level(t + 0.018, t + 0.018 + min(0.11, max(0.05, n - t - 0.02))) for t, n in zip(times, following)]
    before = [_level(t - 0.075, t - 0.008) for t in times]
    return np.fft.rfftfreq(size, 1 / rate), np.array(after), np.array(before)


def find_drums(y: np.ndarray, S: np.ndarray, freqs: np.ndarray, sr: int, hop: int, onsets: List[int]) -> Dict[str, List[float]]:
    """
    Tells kick, snare and toms apart, with limits found anew for the drums of each song.
      kick:  lots of energy below 100 Hz
      snare: the wires still hiss when the click is over, or a quieter hit with the tone of the clear snares
      toms:  a tone above that of the kick which a usual kick of this song does not have
    S: magnitude spectrogram; onsets: frames of all hits.
    """
    found: Dict[str, List[float]] = {"kick": [], "snare": [], "toms": []}
    on = np.array(sorted(onsets), dtype=int)
    count = S.shape[1]
    if not len(on) or np.abs(y).max() < 1e-3:
        return found

    def _band(low: float, high: float) -> Tuple[np.ndarray, float]:
        level = 10 * np.log10((S[(freqs >= low) & (freqs < high)] ** 2).sum(axis=0) + 1e-9)
        top = float(np.percentile(level, 99.5))
        return level - top, top

    (hiss, hiss_top), (sub, sub_top), (body, body_top) = _band(800, 2500), _band(35, 100), _band(110, 260)

    def _around(level: np.ndarray, start, stop, pick) -> np.ndarray:
        a, b = (np.round((np.broadcast_to(x, len(on)) * sr / hop)).astype(int) for x in (start, stop))
        first = np.clip(on + a, 0, count - 1)
        return np.array([pick(level[i:max(i + 1, min(count, j + 1))]) for i, j in zip(first, on + b)], dtype=float)

    gap = np.diff(np.append(on, count)) * hop / sr
    tail = _around(hiss, 0.028, np.clip(gap - 0.012, 0.045, 0.075), np.median)
    tail_rise = tail - _around(hiss, -0.05, -0.015, np.median)
    fades = (gap <= 0.25) | (tail - _around(hiss, 0.17, 0.24, np.median) >= 3)  # a crash would go on
    sub_peak, body_peak = _around(sub, 0, 0.05, np.max), _around(body, 0, 0.05, np.max)
    sub_rise = sub_peak - _around(sub, -0.05, -0.015, np.median)
    body_rise = body_peak - _around(body, -0.05, -0.015, np.median)
    body_over_sub = body_peak + body_top - sub_peak - sub_top
    hiss_over_body = tail + hiss_top - body_peak - body_top

    fq, tone, tone_before = _low_tones(y, sr, on * hop / sr)
    snare_range = (fq >= 120) & (fq <= 290)
    pitch = fq[snare_range][tone[:, snare_range].argmax(axis=1)]

    kick = (sub_peak >= _valley(sub_peak, -22, -7, -12)) & (sub_rise >= 5)

    # Snares without a kick are the clear ones. They tell how this snare sounds
    other = ~kick & (body_peak > -26) & (body_rise >= 5)
    limit = _valley(hiss_over_body[other], -34, -14, -24)
    alone = other & (hiss_over_body >= limit) & (tail > -32)
    snare_pitch = float(np.median(pitch[alone])) if alone.sum() >= 5 else 0.0
    same_pitch = np.abs(pitch - snare_pitch) <= 0.07 * snare_pitch
    alone |= other & same_pitch & (hiss_over_body >= limit - 10) & (tail_rise >= 3) & (body_peak >= -14)
    alone |= other & (tail >= -20) & (tail_rise >= 8) & (hiss_over_body >= -31)
    usual = float(np.percentile(tail[alone], 15)) if alone.sum() >= 5 else -14.0
    hissing = _valley(tail[kick & (tail_rise >= 5)], max(-28, usual - 10), min(-8, usual + 3), usual - 3)
    snare = np.where(kick, (tail >= hissing) & (tail_rise >= 5), alone & (tail_rise >= 3)) & fades & (body_peak > -26)

    # What the kick of this song sounds like by itself, so that its overtones are not taken for a tom
    whole = (fq > 38) & (fq < 270)
    loudest = tone[:, whole].max(axis=1)
    clean = kick & ~snare
    kick_pitch, allowed, kick_balance = 60.0, np.full(len(fq), -7.0), 0.0
    if clean.sum() >= 6:
        lows = (fq >= 38) & (fq <= 95)
        kick_pitch = float(np.median(fq[lows][tone[clean][:, lows].argmax(axis=1)]))
    base = tone[:, np.abs(fq - kick_pitch) <= 5].max(axis=1)
    if clean.sum() >= 6:
        kick &= base >= np.median(base[clean]) - 12  # a low tom reaches below 100 Hz too, but lacks the tone of the kick
        clean &= kick
        shape = tone[clean] - base[clean][:, None]
        allowed = np.maximum(np.median(shape, axis=0) + 7, np.percentile(shape, 85, axis=0) + 2)
        kick_balance = float(np.median(body_over_sub[clean]))
    range_ = (fq >= 76) & (fq <= 270) & (fq > kick_pitch * 1.22)
    t = tone[:, range_]
    stands_out = (
        (t > base[:, None] + allowed[range_])
        & (t > np.percentile(loudest, 95) - 17)
        & (t >= loudest[:, None] - np.where(kick, 5, 9)[:, None])
        & (t - tone_before[:, range_] >= np.where(kick, 9, 5)[:, None])  # not the last hit still ringing
    ).any(axis=1)
    clear = ((t - base[:, None] - allowed[range_] >= 8) & (t >= loudest[:, None] - 4) & (t - tone_before[:, range_] >= 12)).any(axis=1)
    tom = ~snare & stands_out & (body_rise >= 3) & (~kick | clear | (body_over_sub >= kick_balance + 5))
    as_snare = tom & ~kick & same_pitch & (snare_pitch > 0)
    snare, tom = snare | as_snare, tom & ~as_snare
    kick &= ~(tom & (loudest - base > 7))  # a low tom, no kick under it

    for i, *hit in zip(on, kick, snare, tom):
        time = round(float(i * hop / sr), 3)
        for piece, yes in zip(found, hit):
            if yes and (not found[piece] or time - found[piece][-1] >= 0.06):
                found[piece].append(time)
    return found


def analyze_clean_drums(drums_wav: Path) -> Tuple[Dict[str, List[float]], float, float, List[float]]:
    """
    Hits of every drum from the separated drum track, with the tempo and beats of the song.
    Finds the moments of all hits first, then what was struck there (find_drums, find_cymbals).
    """
    import librosa

    y, sr = librosa.load(str(drums_wav), sr=44100, mono=True)
    hop = 256  # ~5.8 ms resolution for crisp simultaneous hit alignment
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    n_frames = S.shape[1]

    onset_full = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    bpm, beats = 0.0, []
    if float(np.sqrt(np.mean(y ** 2))) > 1e-3:
        bpm, beats = track_beats(y, sr, hop)
    if not beats:
        # No drums in this song: take the pulse from the other stems
        y_rest = None
        for name in ("guitar", "piano", "bass", "other"):
            wav = stem_file(drums_wav.parent, name)
            if wav.exists():
                y_stem, _ = librosa.load(str(wav), sr=sr, mono=True)
                y_rest = y_stem if y_rest is None else y_rest + y_stem
        if y_rest is not None:
            bpm, beats = track_beats(y_rest, sr, hop)
    bpm = bpm or 120.0
    # Pulse offset within one beat, for the constant grid of songs without beats
    first_beat = round(beats[0] % (60.0 / bpm), 3) if beats else 0.0

    band = (freqs >= 6200) & (freqs <= 15500)
    cym = S[band].mean(axis=0)  # cymbal shimmer

    # High-frequency onset envelope catches quiet hi-hat solos (e.g. hi-hat count-ins)
    cym_flux_env = np.maximum(0.0, np.diff(cym, prepend=cym[:1]))
    if np.max(cym_flux_env) > 1e-6:
        cym_flux_env = cym_flux_env / np.max(cym_flux_env)

    # Unified onset detection (full-band + hi-hat band)
    f_main = librosa.onset.onset_detect(
        onset_envelope=onset_full, sr=sr, hop_length=hop,
        pre_max=2, post_max=2, pre_avg=5, post_avg=5, delta=0.06, wait=11,
    )
    f_high = librosa.onset.onset_detect(
        onset_envelope=cym_flux_env, sr=sr, hop_length=hop,
        pre_max=2, post_max=2, pre_avg=5, post_avg=5, delta=0.075, wait=11,
    )

    # Merge & deduplicate onsets within 65ms (preferring strongest onset_full peak)
    all_cands = sorted(set(int(x) for x in np.concatenate([f_main, f_high])))
    min_gap_frames = int(0.065 * sr / hop)  # ~11 frames
    unified_frames: List[int] = []
    for f in all_cands:
        if unified_frames and (f - unified_frames[-1]) < min_gap_frames:
            if onset_full[f] > onset_full[unified_frames[-1]]:
                unified_frames[-1] = f
        else:
            unified_frames.append(f)

    if not unified_frames:
        return {piece: [] for piece in DRUM_MIDI}, round(bpm, 1), first_beat, beats

    drums = find_drums(y, S, freqs, sr, hop, unified_frames)
    cymbals = find_cymbals(S, freqs, sr, hop, unified_frames, sorted(sum(drums.values(), [])))
    return {**drums, **cymbals}, round(bpm, 1), first_beat, beats


def analyze_key(stems_dir: Path, stem_names: List[str]) -> str:
    import librosa

    # All pitched stems except the voice
    harmonic_names = [s for s in ("guitar", "piano", "bass", "other") if s in stem_names]
    y_mix = None
    sr = 22050
    for name in harmonic_names:
        y, _ = librosa.load(str(stem_file(stems_dir, name)), sr=sr, mono=True)
        weight = 1.2 if name in ("guitar", "piano") else 0.85
        y_mix = y * weight if y_mix is None else (y_mix + y * weight)

    if y_mix is None or len(y_mix) == 0:
        return "Unknown"

    hop = 2048  # ~93 ms per frame
    chroma = librosa.feature.chroma_cqt(y=y_mix, sr=sr, hop_length=hop)

    # Krumhansl-Schmuckler key estimation
    maj_prof = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    min_prof = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    chroma_sum = chroma.mean(axis=1)
    best_corr, best_key = -2.0, "C major"
    for r in range(12):
        cmaj = float(np.corrcoef(chroma_sum, np.roll(maj_prof, r))[0, 1])
        cmin = float(np.corrcoef(chroma_sum, np.roll(min_prof, r))[0, 1])
        if cmaj > best_corr:
            best_corr, best_key = cmaj, f"{NOTE_NAMES[r]} major"
        if cmin > best_corr:
            best_corr, best_key = cmin, f"{NOTE_NAMES[r]} minor"
    return best_key


CHORD_VERSION = 5  # also in app.js; stored with a song, so the UI can offer to update notes and chords found by an older method
CHORD_TYPES = {  # intervals, and how much better than a simpler chord it has to fit
    "": ((0, 4, 7), 0.03),
    "m": ((0, 3, 7), 0.03),
    "5": ((0, 7), 0.0),
    "7": ((0, 4, 7, 10), 0.09),
    "m7": ((0, 3, 7, 10), 0.09),
    "sus4": ((0, 5, 7), 0.09),
    "sus2": ((0, 2, 7), 0.09),
}


def _chord_steps(beats: List[float], bpm: float, first_beat: float, duration: float) -> Tuple[np.ndarray, np.ndarray]:
    """Edges of all half beats from 0 to the end of the song, and which of them are whole beats."""
    if len(beats) < 2:
        beats = np.arange(first_beat, duration + 60.0 / bpm, 60.0 / bpm)
    b = np.asarray(beats, dtype=float)
    gaps = np.diff(b)
    before = np.arange(b[0], 0, -np.median(gaps[:8]))[:0:-1]
    after = np.arange(b[-1], duration, np.median(gaps[-8:]))[1:]
    b = np.concatenate([before, b, after])
    edges = np.sort(np.concatenate([b, (b[1:] + b[:-1]) / 2]))
    whole = np.isin(edges, b)
    keep = (edges > 0.05) & (edges < duration - 0.05)
    return np.concatenate([[0.0], edges[keep], [duration]]), np.concatenate([[True], whole[keep]])


def _pitch_time(notes: List[Dict], edges: np.ndarray) -> np.ndarray:
    """How much of each step every pitch class sounds, weighted by loudness: (12, steps)."""
    out = np.zeros((12, len(edges) - 1))
    for n in notes:
        first = max(0, int(np.searchsorted(edges, n["start"], "right")) - 1)
        for i in range(first, min(int(np.searchsorted(edges, n["end"])), out.shape[1])):
            overlap = min(edges[i + 1], n["end"]) - max(edges[i], n["start"])
            if overlap > 0.03:
                out[n["midi"] % 12, i] += overlap / (edges[i + 1] - edges[i]) * n.get("velocity", 80) / 90
    return out


def analyze_chords(
    stems_dir: Path,
    stem_names: List[str],
    notes: Dict[str, List[Dict]],
    beats: List[float],
    bpm: float,
    first_beat: float,
    duration: float,
) -> List[Dict]:
    """
    One chord per half beat, then the likeliest path through them, where every change has a price and one
    between two beats a higher price. The transcribed notes decide the type of chord: in the plain spectrum the
    overtones of a distorted guitar look like thirds and sevenths. The spectrum and the bass help with the root.
    """
    import librosa

    sr, hop = 22050, 512

    def _mix(names):
        parts = [librosa.load(str(stem_file(stems_dir, n)), sr=sr, mono=True)[0] for n in names if n in stem_names]
        size = max(map(len, parts), default=0)
        return sum((np.pad(y, (0, size - len(y))) for y in parts), np.zeros(size, dtype=np.float32))

    upper_names = ("guitar", "piano", "other")
    upper, bass = _mix(upper_names), _mix(("bass",))
    size = max(len(upper), len(bass))
    if size < sr or duration < 1:
        return []
    upper, bass = (np.pad(y, (0, size - len(y))) for y in (upper, bass))
    edges, whole = _chord_steps(beats, bpm, first_beat, duration)
    frames = librosa.time_to_frames(edges, sr=sr, hop_length=hop)

    def _per_step(m):
        last = m.shape[-1]
        return np.stack([m[..., min(a, last - 1):max(a + 1, b)].mean(axis=-1) for a, b in zip(frames[:-1], frames[1:])], axis=-1)

    def _chroma(y, low, octaves):
        return _per_step(librosa.feature.chroma_cqt(
            y=y, sr=sr, hop_length=hop, norm=None, fmin=librosa.note_to_hz(low), n_octaves=octaves))

    spectrum = np.sqrt(_chroma(upper, "C2", 5))
    spectrum -= spectrum.min(axis=0)
    spectrum /= np.linalg.norm(spectrum, axis=0) + 1e-9
    low = _chroma(bass, "C1", 3)
    low /= low.max(axis=0) + 1e-9
    level = _per_step(librosa.feature.rms(y=upper + bass, frame_length=2048, hop_length=hop)[0])
    silent = level <= max(1e-4, float(np.percentile(level, 95)) * 0.02)

    played = 0.7 * _pitch_time(notes.get("bass", []), edges)
    for name in upper_names:
        played += _pitch_time(notes.get(name, []), edges)
    certain = np.minimum(1, np.linalg.norm(played, axis=0) / 0.3)  # few or no notes: rely on the spectrum
    played = np.sqrt(played)
    played *= certain / (np.linalg.norm(played, axis=0) + 1e-9)

    labels, scores = [], []
    weight = {0: 1.0, 7: 0.8, 10: 0.6}
    for root in range(12):
        for suffix, (intervals, price) in CHORD_TYPES.items():
            by_notes, by_spectrum = np.zeros(12), np.zeros(12)
            for i in intervals:
                by_notes[(root + i) % 12] = weight.get(i, 0.7)
            # Any note rings with overtones a fifth and a major third up
            for i, w in ((0, 1.0), (7, 0.8), (4, 0.7 if 4 in intervals else 0.2), (3, 0.6 if 3 in intervals else 0.0)):
                by_spectrum[(root + i) % 12] = w
            labels.append(f"{NOTE_NAMES[root]}{suffix}")
            scores.append(
                by_notes / np.linalg.norm(by_notes) @ played
                + 0.5 * (by_spectrum / np.linalg.norm(by_spectrum) @ spectrum)
                + 0.2 * low[root] - price
            )
    labels.append("N.C.")
    fit = np.vstack([12.0 * np.array(scores), np.where(silent, 999.0, -999.0)])

    total, came_from = fit[:, 0], []
    for i in range(1, fit.shape[1]):
        best = int(total.argmax())
        switched = total[best] - (4.0 if whole[i] else 5.8)
        stay = total >= switched
        came_from.append(np.where(stay, np.arange(len(labels)), best))
        total = fit[:, i] + np.where(stay, total, switched)
    path = [int(total.argmax())]
    for prev in reversed(came_from):
        path.append(int(prev[path[-1]]))

    chords: List[Dict] = []
    for i, k in enumerate(reversed(path)):
        end = round(float(edges[i + 1]), 3)
        if chords and chords[-1]["chord"] == labels[k]:
            chords[-1]["end"] = end
        else:
            chords.append({"chord": labels[k], "start": round(float(edges[i]), 3), "end": end})
    return chords


# =============================================================================
# FULL PIPELINE RUNNER
# =============================================================================
def transcribe_melodic_stems(
    stems_dir: Path,
    stem_names: List[str],
    rms_db: Dict[str, float],
    progress_cb: Optional[Callable[[float, str], None]] = None,
    ui_lang: str = "en",
    pct_from: float = 55,
    pct_span: float = 18,
) -> Tuple[Dict[str, List[Dict]], str]:
    import librosa

    notes_by_stem: Dict[str, List[Dict]] = {}
    engine = "basic-pitch-onnx"
    active = [spec for spec in MELODIC_SPECS if spec[0] in stem_names]
    for idx, (sname, lo, hi, _) in enumerate(active):
        # Skip nearly silent piano/other stems (< -48 dBFS) to save time
        if sname in ("piano", "other") and rms_db.get(sname, -60) < -48.0:
            notes_by_stem[sname] = []
            continue
        if progress_cb:
            progress_cb(
                pct_from + (idx / len(active)) * pct_span,
                f"Basic Pitch: розпізнавання нот та MIDI для «{sname}»..."
                if ui_lang == "uk" else f"Basic Pitch: transcribing notes & MIDI for '{sname}'..."
            )
        wav = stem_file(stems_dir, sname)
        notes, engine = transcribe_stem_notes(wav, stem_role=sname, min_midi=lo, max_midi=hi)
        notes_by_stem[sname] = sharpen_starts(notes, librosa.load(str(wav), sr=22050, mono=True)[0])
    return notes_by_stem, engine


def retranscribe_project(
    project_dir: Path,
    data: Dict,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    ui_lang: str = "en",
) -> Dict:
    """
    Notes, drums, beats and chords once more from the saved stems, without separating the song again.
    Returns the changed fields of analysis.json; lyrics, key and everything else stay as they are.
    """
    stems_dir = project_dir / "stems"
    notes, engine = transcribe_melodic_stems(
        stems_dir, data["stems"], data.get("rms_db") or {}, progress_cb, ui_lang, pct_from=5, pct_span=65
    )
    if progress_cb:
        progress_cb(70, "Аналіз ударних і долей..." if ui_lang == "uk" else "Analyzing drums and beats...")
    drums, bpm, first_beat, beats = analyze_clean_drums(stem_file(stems_dir, "drums"))
    if progress_cb:
        progress_cb(90, "Розпізнавання акордів..." if ui_lang == "uk" else "Finding the chords...")
    chords = analyze_chords(stems_dir, data["stems"], notes, beats, bpm, first_beat, data["duration"])
    return {
        "notes": notes, "transcriber": engine,
        "drums": drums, "bpm": bpm, "first_beat": first_beat, "beats": beats,
        "chords": chords, "chord_version": CHORD_VERSION,
    }


def run_full_pipeline(
    input_path: Path,
    project_dir: Path,
    original_filename: str,
    demucs_model: str = "htdemucs_6s",
    whisper_model: str = "small",
    language: str = "auto",
    use_gpu: bool = True,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    ui_lang: str = "en",
) -> Dict:
    t0 = time.time()
    uk = (ui_lang == "uk")
    project_dir.mkdir(parents=True, exist_ok=True)
    stems_dir = project_dir / "stems"

    # 1. Decode audio/video
    if progress_cb:
        progress_cb(5, "FFmpeg: витяг і декодування аудіодоріжки..." if uk else "FFmpeg: extracting and decoding audio track...")
    orig_wav = project_dir / "original.wav"
    duration = decode_to_wav(input_path, orig_wav, sr=44100)

    # 2. Demucs stem separation
    stem_names, waveforms, rms_db = separate_stems(
        orig_wav, stems_dir, model_name=demucs_model, use_gpu=use_gpu, progress_cb=progress_cb, ui_lang=ui_lang
    )

    # 3. Polyphonic note transcription per melodic stem
    notes_by_stem, transcriber_engine = transcribe_melodic_stems(
        stems_dir, stem_names, rms_db, progress_cb, ui_lang
    )

    # 4. Faster-Whisper word-level lyrics on clean isolated vocals
    if progress_cb:
        progress_cb(
            76,
            f"Faster-Whisper ({whisper_model}): розпізнавання слів із чистого вокалу..."
            if uk else f"Faster-Whisper ({whisper_model}): transcribing lyrics from isolated vocals..."
        )
    warnings: List[str] = []
    try:
        lyrics, detected_lang = transcribe_lyrics_whisper(
            stem_file(stems_dir, "vocals"),
            project_dir / "lyrics.lrc",
            model_size=whisper_model,
            language=language,
            use_gpu=use_gpu,
        )
    except Exception as e:
        # E.g. the model is not downloaded yet and the PC is offline. Keep the finished stems and notes.
        print(f"[Whisper failed, continuing without lyrics]: {e}")
        lyrics, detected_lang = [], "unknown"
        warnings.append("lyrics_failed")

    # 5. Clean-stem Drums + Chords + Key + BPM
    if progress_cb:
        progress_cb(
            90,
            "Аналіз чистих ударних (Kick/Snare/Toms/Cymbals), BPM, тональності та акордів..."
            if uk else "Analyzing clean drums (Kick/Snare/Toms/Cymbals), BPM, musical key & chords..."
        )
    drums_hits, bpm, first_beat, beats = analyze_clean_drums(stem_file(stems_dir, "drums"))
    chords = analyze_chords(stems_dir, stem_names, notes_by_stem, beats, bpm, first_beat, duration)
    musical_key = analyze_key(stems_dir, stem_names)

    # Remove giant raw original.wav after stems are ready (stems sum to original!)
    try:
        orig_wav.unlink(missing_ok=True)
    except Exception:
        pass

    elapsed = round(time.time() - t0, 1)
    hw = get_hardware_info()

    result = {
        "id": project_dir.name,
        "filename": original_filename,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": round(duration, 2),
        "bpm": bpm,
        "first_beat": first_beat,
        "beats": beats,
        "key": musical_key,
        "language": detected_lang,
        "demucs_model": demucs_model,
        "whisper_model": whisper_model,
        "transcriber": transcriber_engine,
        "device": hw["device_name"] if (use_gpu and hw["cuda_available"]) else "CPU",
        "elapsed_sec": elapsed,
        "stems": stem_names,
        "rms_db": rms_db,
        "waveforms": waveforms,
        "notes": notes_by_stem,
        "drums": drums_hits,
        "chords": chords,
        "chord_version": CHORD_VERSION,
        "lyrics": lyrics,
        "warnings": warnings,
    }
    result["midi_files"] = write_midi_files(project_dir, result)

    write_json_atomic(project_dir / "analysis.json", result)
    if progress_cb:
        progress_cb(100, f"Готово за {elapsed} с!" if uk else f"Done in {elapsed}s!")
    return result
