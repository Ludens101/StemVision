"""
Suggests where the sections of a song start and what they are: intro, verse, chorus, bridge, instrumental, outro.
Works bar by bar with what the separated tracks make easy to see: who plays how loud, which chords, which words repeat.
"""

import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf

from pipeline import _pitch_time, full_beats, stem_file

KINDS = ("intro", "verse", "prechorus", "chorus", "bridge", "instrumental", "break", "outro")


def _bar_lines(data: Dict, per_bar: int, downbeat: Optional[float]) -> np.ndarray:
    beats = full_beats(data)
    one = int(np.argmin(np.abs(np.array(beats) - downbeat))) if downbeat is not None else 0
    bars = np.array(beats[one % per_bar::per_bar])
    return bars[bars < data["duration"] + 0.5]


def _loudness(stems_dir: Path, name: str, bars: np.ndarray) -> np.ndarray:
    """Per bar: level of the whole sound and of its bright part, in dB."""
    y, sr = sf.read(str(stem_file(stems_dir, name)), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    bright = np.diff(y, prepend=y[:1])
    bright = np.diff(bright, prepend=bright[:1])
    at = np.minimum((np.maximum(bars, 0) * sr).astype(int), len(y))
    out = np.full((2, len(bars) - 1), -90.0)
    for row, signal in enumerate((y, bright)):
        total = np.concatenate([[0.0], np.cumsum(signal.astype(np.float64) ** 2)])
        size = np.maximum(1, np.diff(at))
        out[row] = np.where(np.diff(at) > 0, 10 * np.log10((total[at[1:]] - total[at[:-1]]) / size + 1e-9), -90.0)
    return out


def _repeated_words(lyrics: List[Dict], bars: np.ndarray) -> np.ndarray:
    """Per bar: which share of the words sung is in a phrase that comes again at least 8 bars away."""
    words = [(w["start"], re.sub(r"\W", "", str(w["word"]).lower())) for line in lyrics for w in line.get("words", [])]
    words = [w for w in words if w[1]]
    where = np.array([np.searchsorted(bars, t, "right") - 1 for t, _ in words])
    places: Dict[tuple, List[int]] = {}
    for i in range(len(words) - 2):
        places.setdefault(tuple(w for _, w in words[i:i + 3]), []).append(i)
    again = np.zeros(len(words))
    for spots in places.values():
        for i in spots:
            if any(abs(where[i] - where[j]) >= 8 for j in spots):
                again[i:i + 3] = 1
    out = np.zeros(len(bars) - 1)
    for b in range(len(out)):
        here = where == b
        out[b] = again[here].mean() if here.sum() else 0
    return out


def _features(project_dir: Path, data: Dict, bars: np.ndarray) -> Dict:
    count, levels = len(bars) - 1, {}
    for name in data["stems"]:
        if stem_file(project_dir / "stems", name).exists():
            levels[name] = _loudness(project_dir / "stems", name, bars)
    loudest = max((np.percentile(v[0], 95) for v in levels.values()), default=-90)
    part = {}
    for name, (whole, bright) in levels.items():
        top = np.percentile(whole, 95)
        if top < loudest - 30:  # nothing but the leftovers of the others
            continue
        part[name] = np.clip((whole - top + 24) / 24, 0, 1.1)
        if name in ("drums", "guitar"):
            part[f"{name} bright"] = np.clip((bright - np.percentile(bright, 95) + 24) / 24, 0, 1.1)
    notes = data.get("notes") or {}
    pitch = sum((_pitch_time(notes.get(p, []), bars) * w for p, w in (("bass", 1.0), ("guitar", 0.7), ("piano", 0.5))), np.zeros((12, count)))
    pitch = np.sqrt(pitch)
    pitch /= np.linalg.norm(pitch, axis=0) + 1e-6
    return {"part": part, "pitch": pitch, "again": _repeated_words(data.get("lyrics") or [], bars)}


WEIGHTS = {"vocals": 1.1, "drums": 1.0, "drums bright": 0.8, "guitar": 0.9, "guitar bright": 0.7, "bass": 0.7, "piano": 0.4, "other": 0.4}


def _changes(f: Dict, count: int) -> np.ndarray:
    """How much the music after each bar line differs from the music before it."""
    rows = np.array([WEIGHTS.get(k, 0.5) * v for k, v in f["part"].items()] + [0.7 * f["again"]])
    both = np.vstack([rows, 0.35 * f["pitch"]])
    out = np.zeros(count + 1)
    for i in range(1, count):
        score = 0.0
        for span, weight in ((2, 0.35), (4, 0.65)):
            a, b = both[:, max(0, i - span):i], both[:, i:i + span]
            score += weight * np.linalg.norm(a.mean(axis=1) - b.mean(axis=1))
        out[i] = score
    return out


def _starts(change: np.ndarray, count: int) -> List[int]:
    """The best row of section starts: big changes, at musical distances."""
    peak = np.array([change[i] - 0.5 * max(change[i - 1], change[min(count, i + 1)]) if 0 < i < count else 0 for i in range(count + 1)])
    strength = change + 0.5 * peak
    strength = strength / (np.percentile(strength[1:-1], 90) + 1e-6) if count > 2 else strength

    def _length(n: int) -> float:
        fit = 0.35 if n % 8 == 0 else 0.22 if n % 4 == 0 else 0.0 if n % 2 == 0 else -0.15
        return fit - (3.0 if n < 2 else 1.0 if n < 4 else 0) - 0.05 * max(0, n - 16)

    best, came = np.full(count + 1, -1e9), np.zeros(count + 1, dtype=int)
    best[0] = 0
    for j in range(1, count + 1):
        for i in range(max(0, j - 40), j):
            value = best[i] + _length(j - i) + (strength[j] - 0.95 if j < count else 0)
            if value > best[j]:
                best[j], came[j] = value, i
    out, j = [], count
    while j > 0:
        j = int(came[j])
        out.append(j)
    return out[::-1]


def _split(values: np.ndarray, sizes: np.ndarray) -> Optional[float]:
    """
    The value that best divides the sung sections into quiet and strong ones, or None when they are much the same.
    The first one is a verse in nearly every song, so it belongs to the quiet ones if that is possible.
    """
    order = np.unique(values)
    if values[0] < order[-1] - 0.05:
        order = order[order >= values[0]]
    best, at = 0.0, None
    for low, high in zip(order, order[1:]):
        a = values <= low
        between = abs(np.average(values[a], weights=sizes[a]) - np.average(values[~a], weights=sizes[~a]))
        spread = np.sqrt(np.average((values - np.where(a, np.average(values[a], weights=sizes[a]), np.average(values[~a], weights=sizes[~a]))) ** 2, weights=sizes))
        if between - 2 * spread > best:
            best, at = between - 2 * spread, (low + high) / 2
    return at if best > 0.03 else None


def _names(f: Dict, starts: List[int], count: int) -> List[str]:
    ends = [*starts[1:], count]
    part, sizes = f["part"], np.array([b - a for a, b in zip(starts, ends)], dtype=float)
    none = np.zeros(count)
    mean = lambda row: np.array([row[a:b].mean() for a, b in zip(starts, ends)])
    sung = mean((part.get("vocals", none) > 0.35).astype(float)) >= 0.4
    force = sum(w * mean(part.get(k, none)) for k, w in (("drums", 0.2), ("drums bright", 0.35), ("guitar", 0.2), ("guitar bright", 0.25)))
    band = mean(part.get("drums", none))
    names: List[Optional[str]] = [None] * len(starts)
    voice = np.flatnonzero(sung)
    if len(voice) == 0:
        first, last = (1 if len(starts) > 2 else 0), len(starts) - (1 if len(starts) > 2 else 0)
        return ["intro" if i < first else "outro" if i >= last else "part" for i in range(len(starts))]

    # Choruses are the sung parts with more force, and with words that come again
    score = force + 0.35 * mean(f["again"])
    line = _split(score[voice], sizes[voice])
    for i in voice:
        names[i] = "chorus" if line is not None and score[i] > line else "verse"
    # Repeated words can mislead. One that sounds like a verse, and unlike the other choruses, is a verse
    looks = [_portrait(f, starts, ends, i) for i in range(len(starts))]
    like = lambda i, kind: min((float(np.linalg.norm(looks[i] - looks[j])) for j in voice if j != i and names[j] == kind), default=9.0)
    for i in [i for i in voice if names[i] == "chorus" and like(i, "verse") < 0.7 * like(i, "chorus")]:
        names[i] = "verse"
    choruses = [i for i in voice if names[i] == "chorus"]
    usual = np.median(force[choruses]) if choruses else np.median(force[voice])
    for i in range(len(starts)):
        if names[i]:
            continue
        if i < voice[0]:
            names[i] = "intro"
        elif i > voice[-1]:
            # A strong part with the whole band is still music to play; the rest fades out
            names[i] = "instrumental" if force[i] > usual - 0.12 and i < len(starts) - 1 and sizes[i] >= 8 else "outro"
        else:
            names[i] = "instrumental" if band[i] > 0.4 and force[i] > usual - 0.2 else "break"
    for i in range(len(starts) - 1):
        # A short sung step from the verse up to the chorus
        if names[i] == "verse" and names[i + 1] == "chorus" and i and names[i - 1] == "verse" and sizes[i] <= 8 and score[i] > score[i - 1] + 0.04:
            names[i] = "prechorus"
    if len(choruses) >= 2:
        late = [i for i in voice if names[i] == "verse" and i > choruses[1] and not any(names[j] == "verse" and j > i for j in voice)]
        for i in late:  # the last quiet sung part, unlike the verses before it, on the way to the last chorus
            verses = [j for j in voice if names[j] == "verse" and j < choruses[1]]
            if verses and i < choruses[-1] and min(float(np.linalg.norm(looks[i] - looks[j])) for j in verses) > 0.45:
                names[i] = "bridge"
    return names  # type: ignore[return-value]


def _portrait(f: Dict, starts: List[int], ends: List[int], i: int) -> np.ndarray:
    rows = np.array([v for k, v in f["part"].items() if k != "vocals"])
    return np.concatenate([rows[:, starts[i]:ends[i]].mean(axis=1), 0.6 * f["pitch"][:, starts[i]:ends[i]].mean(axis=1)])


def find_sections(project_dir: Path, data: Dict, per_bar: int = 4, downbeat: Optional[float] = None) -> List[Dict]:
    """[{"start": seconds, "kind": one of KINDS or "part"}] in order; the first one starts with the first bar."""
    bars = _bar_lines(data, per_bar, downbeat)
    count = len(bars) - 1
    if count < 8:
        return []
    features = _features(project_dir, data, bars)
    if not features["part"]:
        return []
    starts = _starts(_changes(features, count), count)
    ends = [*starts[1:], count]
    out: List[Dict] = []
    for i, kind in enumerate(_names(features, starts, count)):
        if out and out[-1]["kind"] == kind != "part":
            # Two verses in a row are one, unless both are long and clearly sound different
            long = min(ends[i] - starts[i], ends[i - 1] - starts[i - 1]) >= 8
            apart = float(np.linalg.norm(_portrait(features, starts, ends, i) - _portrait(features, starts, ends, i - 1)))
            if kind in ("intro", "break", "outro") or not long or apart < 0.6:
                continue
        out.append({"start": round(max(0.0, float(bars[starts[i]])), 3) if i else 0.0, "kind": kind})
    return out
