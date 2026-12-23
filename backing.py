"""Backing tracks: a song without some of its parts, slower or faster, with an optional metronome click."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from pipeline import full_beats, get_ffmpeg_exe, stem_file

SR = 44100


def _ffmpeg(args: List[str], audio: np.ndarray) -> bytes:
    """Sends stereo audio through FFmpeg and returns what it writes to stdout."""
    cmd = [get_ffmpeg_exe(), "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0", *args]
    res = subprocess.run(cmd, input=audio.astype("<f4").tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {res.stderr.decode('utf-8', 'replace')[-500:]}")
    return res.stdout


def stretch(audio: np.ndarray, speed: float, semitones: int = 0, drums: bool = False) -> np.ndarray:
    """Changes speed and pitch, each without the other. The result has exactly the expected length."""
    size = round(len(audio) / speed)
    pitch = 2 ** (semitones / 12)
    # Rubber Band places everything by a point `ahead` of it, so a slowed hit would come too early and one played
    # lower too late (measured: 47 ms at 40% speed). Silence in front leaves room to cut the right amount off again.
    ahead, front = (0.0127 if drums else 0.031), 0.2
    cut = (front - ahead) / speed + ahead + ahead * (1 / pitch - 1) / speed
    band = f"rubberband=tempo={speed}:pitch={pitch}" + (":transients=crisp:window=short" if drums else "")
    rest = speed / pitch  # resampling to another pitch changes the speed too
    plain = f"asetrate={round(SR * pitch)},aresample={SR}," if semitones else ""
    plain += f"atempo={rest}" if rest >= 0.5 else f"atempo=0.5,atempo={rest / 0.5}"
    try:
        raw = _ffmpeg(["-af", band, "-f", "f32le", "pipe:1"], np.pad(audio, ((round(front * SR),) * 2, (0, 0))))
    except RuntimeError:  # not every FFmpeg has Rubber Band
        raw, cut = _ffmpeg(["-af", plain, "-f", "f32le", "pipe:1"], audio), 0.0
    out = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)[round(cut * SR):round(cut * SR) + size]
    return np.pad(out, ((0, size - len(out)), (0, 0)))


def click_times(
    beats: List[float], one: int, per_bar: int, start: float, end: float, speed: float, clicks: str
) -> Tuple[float, List[Tuple[float, bool]]]:
    """
    Returns (seconds to add in front, [(time in the file, accented)]). beats[one] is the first beat of a bar.
    The count-in is one bar on the song's own beats, so a start in the middle of a bar is counted right.
    """
    if clicks == "none" or len(beats) < 2:
        return 0.0, []
    i = int(np.clip(np.searchsorted(beats, start + 1e-6, "right") - 1, 0, len(beats) - 2))
    step = beats[i + 1] - beats[i]
    at = i + (start - beats[i]) / step  # the start, counted in beats
    first = int(np.ceil(at - per_bar - 0.03))
    lead = (at - first) * step / speed
    out = [((n - first) * step / speed, (n - one) % per_bar == 0) for n in range(first, first + per_bar + 1) if n < at - 0.03]
    if clicks == "all":
        out += [
            (lead + max(0.0, t - start) / speed, (n - one) % per_bar == 0)
            for n, t in enumerate(beats) if start - 0.03 * step <= t < end - 0.02
        ]
    return lead, out


def _click(accent: bool) -> np.ndarray:
    t = np.arange(int(0.05 * SR)) / SR
    return 0.5 * np.sin(2 * np.pi * (1760 if accent else 1175) * t) * np.exp(-90 * t)


def make_backing_track(
    project_dir: Path,
    data: Dict,
    out_path: Path,
    gains: Dict[str, float],
    speed: float = 1.0,
    start: float = 0.0,
    end: Optional[float] = None,
    clicks: str = "none",
    per_bar: int = 4,
    downbeat: Optional[float] = None,
    transpose: int = 0,
):
    """Writes an MP3 or WAV, depending on the name of out_path. `clicks` is "none", "count" or "all"."""
    duration = float(data["duration"])
    end = min(duration, end if end is not None else duration)
    first, size = round(start * SR), round((end - start) * SR)
    fade = np.linspace(0, 1, min(size, int(0.006 * SR)), dtype=np.float32)[:, None]

    def _group(stems: List[str], drums: bool) -> Optional[np.ndarray]:
        if not stems:
            return None
        mix = np.zeros((size, 2), dtype=np.float32)
        for stem in stems:
            y, _ = sf.read(str(stem_file(project_dir / "stems", stem)), start=first, frames=size, dtype="float32", always_2d=True)
            mix[:len(y)] += y * gains[stem]
        if start > 0:
            mix[:len(fade)] *= fade
        if end < duration:
            mix[size - len(fade):] *= fade[::-1]
        shift = 0 if drums else transpose
        return stretch(mix, speed, shift, drums) if speed != 1 or shift else mix

    # Drums on their own, with settings that keep hits sharp but would make long notes rough
    wanted = [s for s, gain in gains.items() if gain > 0]
    groups = ([s for s in wanted if s != "drums"], False), ([s for s in wanted if s == "drums"], True)
    with ThreadPoolExecutor(2) as pool:
        mix = sum(g for g in pool.map(lambda g: _group(*g), groups) if g is not None)

    beats = full_beats(data)
    one = int(np.argmin(np.abs(np.array(beats) - downbeat))) if downbeat is not None else 0
    lead, marks = click_times(beats, one, per_bar, start, end, speed, clicks)
    if lead:
        mix = np.concatenate([np.zeros((round(lead * SR), 2), dtype=np.float32), mix])
    for time, accent in marks:
        at = round(time * SR)
        sound = _click(accent)[: max(0, len(mix) - at)]
        mix[at:at + len(sound)] += sound[:, None].astype(np.float32)

    peak = float(np.abs(mix).max(initial=0))
    if peak > 0.98:
        mix *= 0.98 / peak
    if out_path.suffix == ".wav":
        sf.write(str(out_path), mix, SR, subtype="PCM_16")
    else:
        tags = [f"title={data.get('title') or Path(data['filename']).stem}", f"artist={data.get('artist', '')}"]
        _ffmpeg([*(x for tag in tags for x in ("-metadata", tag)), "-c:a", "libmp3lame", "-b:a", "256k", str(out_path)], mix)
