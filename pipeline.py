"""
StemVision v2 — Local AI Audio Analysis Pipeline
100% local execution (no cloud APIs):
  1. FFmpeg decode (audio or video -> 44.1 kHz stereo WAV)
  2. Demucs (htdemucs_6s / htdemucs) -> 6 or 4 studio-quality stems
  3. Basic Pitch (ONNX) -> polyphonic notes & MIDI for Guitar, Bass, Piano, Vocals
  4. Faster-Whisper -> word-level & line-level karaoke lyrics from clean vocals
  5. Clean-stem Drum Transcription (Kick/Snare/Toms/Hi-Hat/Crash) + Chords + BPM + Key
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

def encode_mp3_for_web(wav_path: Path, mp3_path: Path):
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y",
        "-i", str(wav_path),
        "-codec:a", "libmp3lame",
        "-b:a", "192k",
        str(mp3_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        mp3_path.unlink(missing_ok=True)  # the server falls back to the WAV when there is no MP3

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

def separate_stems_demucs(
    wav_path: Path,
    stems_dir: Path,
    model_name: str = "htdemucs_6s",
    use_gpu: bool = True,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    ui_lang: str = "en",
) -> Tuple[List[str], Dict[str, List[float]], Dict[str, float]]:
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    uk = (ui_lang == "uk")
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

    stems_dir.mkdir(parents=True, exist_ok=True)
    stem_names: List[str] = list(model.sources)
    waveforms: Dict[str, List[float]] = {}
    rms_db: Dict[str, float] = {}

    for idx, name in enumerate(stem_names):
        if progress_cb:
            progress_cb(
                42 + (idx / len(stem_names)) * 10,
                f"Збереження партії «{name}» (WAV + MP3)..."
                if uk else f"Saving stem '{name}' (WAV + MP3)..."
            )
        stem_audio = np.clip(sources_np[idx].T, -1.0, 1.0)  # (N, 2)
        rms = float(np.sqrt(np.mean(stem_audio ** 2)) + 1e-9)
        rms_db[name] = round(20.0 * math.log10(rms), 1)
        waveforms[name] = compute_waveform_peaks(stem_audio, 600)

        out_wav = stems_dir / f"{name}.wav"
        out_mp3 = stems_dir / f"{name}.mp3"
        sf.write(str(out_wav), stem_audio, sr, subtype="PCM_16")
        encode_mp3_for_web(out_wav, out_mp3)

    if device == "cuda":
        torch.cuda.empty_cache()

    return stem_names, waveforms, rms_db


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
DRUM_MIDI = {"kick": (36, 0.08, 110), "snare": (38, 0.08, 105), "toms": (45, 0.10, 95), "hihat": (42, 0.05, 80)}
MIDI_PPQ = 480


def _midi_time_map(data: Dict, per_bar: int, downbeat: Optional[float]) -> Tuple[List[float], List[int], int]:
    """
    Pins song time to MIDI ticks, one point per beat, so bars in the file are bars of the song while
    every note still sounds at its real time. Returns (times, ticks, beats in the bar before `downbeat`).
    """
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


def build_midi(data: Dict, stem: str, per_bar: int = 4, downbeat: Optional[float] = None):
    """One part of an analysis as a MIDI file with the song's own tempo, bars and key."""
    import mido

    times, ticks, pickup = _midi_time_map(data, per_bar, downbeat)
    mid = mido.MidiFile(type=1, ticks_per_beat=MIDI_PPQ)

    # (tick, order at the same tick, message)
    meta = [(0, 0, mido.MetaMessage("time_signature", numerator=pickup or per_bar, denominator=4))]
    if pickup and pickup != per_bar:
        meta.append((ticks[1], 0, mido.MetaMessage("time_signature", numerator=per_bar, denominator=4)))
    key = _midi_key(data.get("key", ""))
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
        pitch = max(0, min(127, int(n["midi"])))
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


def analyze_clean_drums(drums_wav: Path) -> Tuple[Dict[str, List[float]], float, float, List[float]]:
    """
    Unified onset detection + multi-label acoustic classification on isolated Demucs drums.
    Prevents double-kick resonance echoes, vertically aligns simultaneous hits,
    and distinguishes Floor/Rack Toms from Snare (using snare shell 210-700Hz + wire 1.4-5.2kHz).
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
            wav = drums_wav.with_name(f"{name}.wav")
            if wav.exists():
                y_stem, _ = librosa.load(str(wav), sr=sr, mono=True)
                y_rest = y_stem if y_rest is None else y_rest + y_stem
        if y_rest is not None:
            bpm, beats = track_beats(y_rest, sr, hop)
    bpm = bpm or 120.0
    # Pulse offset within one beat, for the constant grid of the old UI
    first_beat = round(beats[0] % (60.0 / bpm), 3) if beats else 0.0

    # 5 physically grounded acoustic bands
    def band_mean(lo: float, hi: float) -> np.ndarray:
        m = (freqs >= lo) & (freqs <= hi)
        return S[m].mean(axis=0) if np.any(m) else np.zeros(n_frames, dtype=np.float32)

    sub = band_mean(35, 105)        # Kick fundamental
    tom = band_mean(115, 225)       # Floor/Rack Tom body (above kick sub)
    sn_body = band_mean(215, 720)   # Snare shell fundamental
    sn_wire = band_mean(1400, 5200) # Snare wire crack / snap
    cym = band_mean(6200, 15500)    # Hi-hat / Crash shimmer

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
        return {"kick": [], "snare": [], "toms": [], "hihat": []}, round(bpm, 1), first_beat, beats

    # Extract per-onset attack energy & pre-hit flux across all detected hits
    feats = []
    for f in unified_frames:
        a0, a1 = max(0, f - 1), min(n_frames, f + 5)  # ~35ms attack window
        p0, p1 = max(0, f - 7), max(1, f - 2)          # preceding 30ms baseline
        es = float(sub[a0:a1].max())
        et = float(tom[a0:a1].max())
        esb = float(sn_body[a0:a1].max())
        esw = float(sn_wire[a0:a1].max())
        ec = float(cym[a0:a1].max())

        fs = max(0.0, es - float(sub[p0:p1].mean()))
        ft = max(0.0, et - float(tom[p0:p1].mean()))
        fsb = max(0.0, esb - float(sn_body[p0:p1].mean()))
        fsw = max(0.0, esw - float(sn_wire[p0:p1].mean()))
        fc = max(0.0, ec - float(cym[p0:p1].mean()))
        t_sec = round(float(librosa.frames_to_time(f, sr=sr, hop_length=hop)), 3)
        feats.append((t_sec, es, et, esb, esw, ec, fs, ft, fsb, fsw, fc))

    arr_es = np.array([x[1] for x in feats])
    arr_et = np.array([x[2] for x in feats])
    arr_esb = np.array([x[3] for x in feats])
    arr_esw = np.array([x[4] for x in feats])
    arr_fs = np.array([x[6] for x in feats])
    arr_ft = np.array([x[7] for x in feats])
    arr_fsb = np.array([x[8] for x in feats])
    arr_fc = np.array([x[10] for x in feats])

    p_sub = float(np.percentile(arr_es, 75)) + 1e-6
    p_sub_f = float(np.percentile(arr_fs, 75)) + 1e-6
    p_tom = float(np.percentile(arr_et, 75)) + 1e-6
    p_tom_f = float(np.percentile(arr_ft, 75)) + 1e-6
    p_snb = float(np.percentile(arr_esb, 75)) + 1e-6
    p_snb_f = float(np.percentile(arr_fsb, 75)) + 1e-6
    p_snw = float(np.percentile(arr_esw, 75)) + 1e-6
    p_cym_f = float(np.percentile(arr_fc, 65)) + 1e-6

    kick_times: List[float] = []
    snare_times: List[float] = []
    tom_times: List[float] = []
    hihat_times: List[float] = []

    for (t_sec, es, et, esb, esw, ec, fs, ft, fsb, fsw, fc) in feats:
        # 1. KICK: strong sub energy + sharp sub attack, not snare bleed, min 135ms refractory period
        is_kick = (
            es >= p_sub * 0.30
            and fs >= p_sub_f * 0.24
            and es >= esb * 1.8
            and (not kick_times or (t_sec - kick_times[-1]) >= 0.135)
        )

        # 2. SNARE: distinct snare body (215-720Hz) + snare wire crack (1.4-5.2kHz),
        #    with strong ratio over sub/tom so Floor Tom + Kick doesn't trigger false Snare
        snb_over_sub = esb / (es + 1e-5)
        snw_over_tom = esw / (et + 1e-5)
        is_pure_snare = (
            esb >= p_snb * 0.42
            and fsb >= p_snb_f * 0.30
            and esw >= p_snw * 0.38
            and (snb_over_sub >= 0.14 or snw_over_tom >= 0.095)
        )
        # Also catch snare layered with kick (like Verse 2nd half where sn_body jumps sharply)
        is_layered_snare = (
            esb >= p_snb * 0.62
            and fsb >= p_snb_f * 0.40
            and esw >= p_snw * 0.48
            and snb_over_sub >= 0.105
        )
        is_snare = (is_pure_snare or is_layered_snare) and (not snare_times or (t_sec - snare_times[-1]) >= 0.115)

        # 3. TOMS (Floor/Rack Tom): strong 115-225Hz tom resonance without dominant snare body
        is_tom = (
            not is_snare
            and et >= p_tom * 0.48
            and ft >= p_tom_f * 0.36
            and (et / (esb + 1e-5) >= 3.0)
            and (not is_kick or (et / (es + 1e-5) >= 0.32))
            and (not tom_times or (t_sec - tom_times[-1]) >= 0.13)
        )

        # 4. HI-HAT / CRASH: sharp high-band (>6.2kHz) flux OR high-frequency dominance (quiet hat solos)
        cym_dominance = ec / (es + et + esb + 1e-5)
        is_hat = (
            (fc >= p_cym_f * 0.42 and ec >= 0.25)
            or (cym_dominance >= 0.20 and fc >= 0.04)
        ) and (not hihat_times or (t_sec - hihat_times[-1]) >= 0.075)

        if is_kick:
            kick_times.append(t_sec)
        if is_snare:
            snare_times.append(t_sec)
        if is_tom:
            tom_times.append(t_sec)
        if is_hat:
            hihat_times.append(t_sec)

    return {
        "kick": kick_times,
        "snare": snare_times,
        "toms": tom_times,
        "hihat": hihat_times,
    }, round(bpm, 1), first_beat, beats


def analyze_chords_and_key(stems_dir: Path, stem_names: List[str]) -> Tuple[List[Dict], str]:
    import librosa

    # Combine harmonic stems (guitar + piano + bass + other) for rock-solid chord detection
    harmonic_names = [s for s in ("guitar", "piano", "bass", "other") if s in stem_names]
    y_mix = None
    sr = 22050
    for name in harmonic_names:
        y, _ = librosa.load(str(stems_dir / f"{name}.wav"), sr=sr, mono=True)
        weight = 1.2 if name in ("guitar", "piano") else 0.85
        y_mix = y * weight if y_mix is None else (y_mix + y * weight)

    if y_mix is None or len(y_mix) == 0:
        return [], "Unknown"

    hop = 2048  # ~93 ms per frame
    chroma = librosa.feature.chroma_cqt(y=y_mix, sr=sr, hop_length=hop)
    times = librosa.times_like(chroma, sr=sr, hop_length=hop)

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

    # Chord templates (Major, Minor, Power 5th)
    templates = []
    labels = []
    for r in range(12):
        for suffix, intervals in [("", (0, 4, 7)), ("m", (0, 3, 7)), ("5", (0, 7))]:
            vec = np.zeros(12)
            for iv in intervals:
                vec[(r + iv) % 12] = 1.0
            vec /= np.linalg.norm(vec)
            templates.append(vec)
            labels.append(f"{NOTE_NAMES[r]}{suffix}")
    T_mat = np.stack(templates, axis=0)  # (36, 12)

    # Smooth chromagram over ~0.65s window to prevent chord jitter
    from scipy.ndimage import uniform_filter1d
    chroma_smooth = uniform_filter1d(chroma, size=7, axis=1)
    norms = np.linalg.norm(chroma_smooth, axis=0, keepdims=True) + 1e-8
    scores = T_mat @ (chroma_smooth / norms)
    energy = chroma_smooth.sum(axis=0)
    e_thresh = float(np.percentile(energy, 15)) * 0.6

    raw_chords = []
    for i in range(chroma_smooth.shape[1]):
        if energy[i] < e_thresh:
            raw_chords.append("N.C.")
        else:
            raw_chords.append(labels[int(np.argmax(scores[:, i]))])

    # Merge consecutive identical chords (min duration 0.35s)
    chords_out: List[Dict] = []
    cur = None
    for i, ch in enumerate(raw_chords):
        t = float(times[i])
        t_next = float(times[i + 1]) if i + 1 < len(times) else t + 0.1
        if cur and cur["chord"] == ch:
            cur["end"] = round(t_next, 2)
        else:
            if cur and (cur["end"] - cur["start"]) >= 0.35:
                chords_out.append(cur)
            cur = {"chord": ch, "start": round(t, 2), "end": round(t_next, 2)}
    if cur and (cur["end"] - cur["start"]) >= 0.35:
        chords_out.append(cur)

    return chords_out, best_key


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
        notes_by_stem[sname], engine = transcribe_stem_notes(
            stems_dir / f"{sname}.wav", stem_role=sname, min_midi=lo, max_midi=hi
        )
    return notes_by_stem, engine


def retranscribe_project(
    project_dir: Path,
    data: Dict,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    ui_lang: str = "en",
) -> Dict:
    """
    Notes, drums and beats once more from the saved stems, without separating the song again.
    Returns the changed fields of analysis.json; lyrics and everything else stay as they are.
    """
    stems_dir = project_dir / "stems"
    notes, engine = transcribe_melodic_stems(
        stems_dir, data["stems"], data.get("rms_db") or {}, progress_cb, ui_lang, pct_from=5, pct_span=65
    )
    if progress_cb:
        progress_cb(70, "Аналіз ударних і долей..." if ui_lang == "uk" else "Analyzing drums and beats...")
    drums, bpm, first_beat, beats = analyze_clean_drums(stems_dir / "drums.wav")
    return {
        "notes": notes, "transcriber": engine,
        "drums": drums, "bpm": bpm, "first_beat": first_beat, "beats": beats,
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
    stem_names, waveforms, rms_db = separate_stems_demucs(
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
            stems_dir / "vocals.wav",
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
            "Аналіз чистих ударних (Kick/Snare/Toms/Hi-Hat), BPM, тональності та акордів..."
            if uk else "Analyzing clean drums (Kick/Snare/Toms/Hi-Hat), BPM, musical key & chords..."
        )
    drums_hits, bpm, first_beat, beats = analyze_clean_drums(stems_dir / "drums.wav")
    chords, musical_key = analyze_chords_and_key(stems_dir, stem_names)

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
        "lyrics": lyrics,
        "warnings": warnings,
    }
    result["midi_files"] = write_midi_files(project_dir, result)

    write_json_atomic(project_dir / "analysis.json", result)
    if progress_cb:
        progress_cb(100, f"Готово за {elapsed} с!" if uk else f"Done in {elapsed}s!")
    return result
