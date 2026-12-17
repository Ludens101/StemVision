"""
StemVision v2 — Local AI Audio Analysis Pipeline
100% local execution (no cloud APIs):
  1. FFmpeg decode (audio or video -> 44.1 kHz stereo WAV)
  2. Demucs (htdemucs_6s / htdemucs) -> 6 or 4 studio-quality stems
  3. Basic Pitch (ONNX) -> polyphonic notes & MIDI for Guitar, Bass, Piano, Vocals
  4. Faster-Whisper -> word-level & line-level karaoke lyrics from clean vocals
  5. Clean-stem Drum Transcription (Kick/Snare/Toms/Hi-Hat/Crash) + Chords + BPM + Key
"""

import json
import math
import os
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
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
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
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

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

    with torch.no_grad():
        sources = apply_model(
            model,
            wav_norm[None].to(device),
            device=device,
            shifts=1,
            split=True,
            overlap=0.25,
            progress=False,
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
def _save_notes_to_midi(notes: List[Dict], midi_path: Path, program: int = 0, is_drum: bool = False):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=program, is_drum=is_drum)
    for ev in notes:
        start = max(0.0, float(ev["start"]))
        end = max(start + 0.04, float(ev["end"]))
        pitch = int(max(0, min(127, ev["midi"])))
        vel = int(max(20, min(127, ev.get("velocity", 90))))
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end))
    pm.instruments.append(inst)
    pm.write(str(midi_path))


def transcribe_stem_notes(
    wav_path: Path,
    midi_out: Path,
    stem_role: str,
    min_midi: int,
    max_midi: int,
    gm_program: int = 0,
) -> Tuple[List[Dict], str]:
    """
    Transcribes a clean isolated stem to polyphonic notes + .mid file.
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

        _save_notes_to_midi(notes, midi_out, program=gm_program)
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
    _save_notes_to_midi(notes, midi_out, program=gm_program)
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

    # Save LRC file
    lrc_lines = []
    for ln in lines:
        t = ln["start"]
        mm = int(t // 60)
        ss = t % 60
        lrc_lines.append(f"[{mm:02d}:{ss:05.2f}] {ln['text']}")
    lrc_out.write_text("\n".join(lrc_lines), encoding="utf-8")

    return lines, detected_lang


# =============================================================================
# STAGE 5: CLEAN-STEM DRUM TRANSCRIPTION, BPM, KEY & CHORDS
# =============================================================================
def analyze_clean_drums(drums_wav: Path, midi_out: Path) -> Tuple[Dict[str, List[float]], float, float]:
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

    # Estimate accurate BPM and first beat on isolated drums
    onset_full = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_full, sr=sr, hop_length=hop)
    bpm = float(np.atleast_1d(tempo)[0]) if tempo is not None else 120.0
    if bpm < 70:
        bpm *= 2.0
    first_beat = 0.0
    if beat_frames is not None and len(beat_frames) > 0:
        first_beat = float(librosa.frames_to_time(int(beat_frames[0]), sr=sr, hop_length=hop))
        beat_sec = 60.0 / max(40.0, bpm)
        # Fold first_beat modulo 1 beat so measure grid starts near 0.0 aligned with real pulse
        first_beat = round(first_beat % beat_sec, 3)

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
        return {"kick": [], "snare": [], "toms": [], "hihat": []}, round(bpm, 1), first_beat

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

    # Save General MIDI drum track (Channel 10)
    drum_midi_notes = []
    for t in kick_times:
        drum_midi_notes.append({"midi": 36, "start": t, "end": t + 0.08, "velocity": 110})
    for t in snare_times:
        drum_midi_notes.append({"midi": 38, "start": t, "end": t + 0.08, "velocity": 105})
    for t in tom_times:
        drum_midi_notes.append({"midi": 45, "start": t, "end": t + 0.10, "velocity": 95})
    for t in hihat_times:
        drum_midi_notes.append({"midi": 42, "start": t, "end": t + 0.05, "velocity": 80})
    drum_midi_notes.sort(key=lambda x: x["start"])
    _save_notes_to_midi(drum_midi_notes, midi_out, program=0, is_drum=True)

    return {
        "kick": kick_times,
        "snare": snare_times,
        "toms": tom_times,
        "hihat": hihat_times,
    }, round(bpm, 1), first_beat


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
    midi_dir = project_dir / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)

    # 1. Decode audio/video
    if progress_cb:
        progress_cb(5, "FFmpeg: витяг і декодування аудіодоріжки..." if uk else "FFmpeg: extracting and decoding audio track...")
    orig_wav = project_dir / "original.wav"
    duration = decode_to_wav(input_path, orig_wav, sr=44100)

    # 2. Demucs stem separation
    stem_names, waveforms, rms_db = separate_stems_demucs(
        orig_wav, stems_dir, model_name=demucs_model, use_gpu=use_gpu, progress_cb=progress_cb, ui_lang=ui_lang
    )

    # 3. Polyphonic Note & MIDI Transcription per melodic stem
    melodic_specs = [
        ("guitar", 40, 88, 29),  # Electric Guitar (overdriven)
        ("bass",   28, 60, 33),  # Electric Bass
        ("vocals", 45, 88, 52),  # Choir/Voice
        ("piano",  21, 108, 0),  # Acoustic Piano
        ("other",  36, 96, 80),  # Synth/Other
    ]
    notes_by_stem: Dict[str, List[Dict]] = {}
    transcriber_engine = "basic-pitch-onnx"
    active_melodic = [spec for spec in melodic_specs if spec[0] in stem_names]
    for idx, (sname, lo, hi, prog) in enumerate(active_melodic):
        # Skip nearly silent piano/other stems (< -48 dBFS) to save time
        if sname in ("piano", "other") and rms_db.get(sname, -60) < -48.0:
            notes_by_stem[sname] = []
            continue
        if progress_cb:
            progress_cb(
                55 + (idx / max(1, len(active_melodic))) * 18,
                f"Basic Pitch: розпізнавання нот та MIDI для «{sname}»..."
                if uk else f"Basic Pitch: transcribing notes & MIDI for '{sname}'..."
            )
        n_list, eng = transcribe_stem_notes(
            stems_dir / f"{sname}.wav",
            midi_dir / f"{sname}.mid",
            stem_role=sname,
            min_midi=lo,
            max_midi=hi,
            gm_program=prog,
        )
        notes_by_stem[sname] = n_list
        transcriber_engine = eng

    # 4. Faster-Whisper word-level lyrics on clean isolated vocals
    if progress_cb:
        progress_cb(
            76,
            f"Faster-Whisper ({whisper_model}): розпізнавання слів із чистого вокалу..."
            if uk else f"Faster-Whisper ({whisper_model}): transcribing lyrics from isolated vocals..."
        )
    lyrics, detected_lang = transcribe_lyrics_whisper(
        stems_dir / "vocals.wav",
        project_dir / "lyrics.lrc",
        model_size=whisper_model,
        language=language,
        use_gpu=use_gpu,
    )

    # 5. Clean-stem Drums + Chords + Key + BPM
    if progress_cb:
        progress_cb(
            90,
            "Аналіз чистих ударних (Kick/Snare/Toms/Hi-Hat), BPM, тональності та акордів..."
            if uk else "Analyzing clean drums (Kick/Snare/Toms/Hi-Hat), BPM, musical key & chords..."
        )
    drums_hits, bpm, first_beat = analyze_clean_drums(stems_dir / "drums.wav", midi_dir / "drums.mid")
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
        "midi_files": sorted([p.stem for p in midi_dir.glob("*.mid")]),
    }

    (project_dir / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf-8"
    )
    if progress_cb:
        progress_cb(100, f"Готово за {elapsed} с!" if uk else f"Done in {elapsed}s!")
    return result
