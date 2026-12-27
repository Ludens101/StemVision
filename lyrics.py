"""
Recognizes the words of a song with Whisper.
Whisper is made for speech. Given a whole song it skips verses, repeats itself during long screams and invents
closing phrases of videos in silence. So: only the sung phrases are read, each on its own, up to three times with
more or less of the band behind the voice, and the reading that is surest and agrees best with the others is kept.
"""

import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

SR = 16000
STEP = 160  # samples per level value, 10 ms
LONGEST = 2600  # steps; Whisper hears 30 s at once
BAND = (0.3, 0.0, 1.0)  # how much of the band is mixed to the voice, best first; without a graphics card only the first
# What Whisper learned from subtitles and says when nobody sings
INVENTED = re.compile(
    r"дякую за (перегляд|увагу)|спасибо за (просмотр|внимание)|субтитр|звучить музика|продолжение следует"
    r"|thanks? (you )?for (watching|listening)|see you next time|subtitles? by|amara\.org", re.I)
POLITE = {"thank you", "thanks", "you", "bye", "дякую", "спасибо"}  # invented too, when it is all that was heard

Word = Dict  # start, end, word, sure


def _runs(on: np.ndarray) -> List[Tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def sung_parts(voice: np.ndarray) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """Where the voice sounds, in steps, and its level in dB. Goes by loudness: speech detectors miss much singing."""
    n = len(voice) // STEP
    power = (voice[:n * STEP].reshape(n, STEP) ** 2).mean(axis=1) if n else np.zeros(0)
    level = 10 * np.log10(np.convolve(power, np.ones(5) / 5, "same") + 1e-12) if n else power
    if not n or np.percentile(level, 98) < -48:  # only traces of other instruments
        return [], level
    on = level > np.percentile(level, 95) - 28
    for (_, end), (start, _) in zip(_runs(on), _runs(on)[1:]):
        if start - end < 40:
            on[end:start] = True
    return [(a, b) for a, b in _runs(on) if b - a >= 15], level


def phrases(parts: List[Tuple[int, int]], level: np.ndarray) -> List[Tuple[int, int]]:
    """Groups what is sung into pieces Whisper can take at once, cut at rests or else at the quietest moment."""
    smooth = np.convolve(level, np.ones(15) / 15, "same") if len(level) else level
    out: List[List[int]] = []
    for start, end in parts:
        if out and start - out[-1][1] < 200 and end - out[-1][0] <= LONGEST:
            out[-1][1] = end
            continue
        while end - start > LONGEST:
            cut = start + 1200 + int(np.argmin(smooth[start + 1200:start + LONGEST]))
            out.append([start, cut])
            start = cut
        out.append([start, end])
    return [(a, b) for a, b in out]


def _key(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


def _text(words: List[Word]) -> str:
    return " ".join(_key(w["word"]) for w in words)


def _without_loops(words: List[Word]) -> List[Word]:
    """Whisper can get stuck on a long note and repeat a few words dozens of times; four of them are left."""
    out, i = [], 0
    keys = [_key(w["word"]) for w in words]
    while i < len(words):
        for size in range(1, 7):
            times = 1
            while keys[i + times * size:i + (times + 1) * size] == keys[i:i + size]:
                times += 1
            if times > 8:
                out += words[i:i + 4 * size]
                i += times * size
                break
        else:
            out.append(words[i])
            i += 1
    return out


def tidy(segments, offset: float) -> List[Word]:
    """The words of one reading, without what Whisper made up. `last` marks the ends of its lines."""
    words: List[Word] = []
    for segment in segments:
        if INVENTED.search(segment.text):
            continue
        first = len(words)
        for w in segment.words or []:
            if not w.word.strip():
                continue
            if len(words) > first and not w.word[0].isspace():  # the rest of a word such as п'ять or з-під
                words[-1].update(word=words[-1]["word"] + w.word.strip(), end=offset + w.end)
            elif _key(w.word):
                words.append({"start": offset + w.start, "end": offset + w.end, "word": w.word.strip(), "sure": w.probability, "last": False})
        line = words[first:]
        if len(line) >= 4 and line[-1]["end"] - line[0]["start"] < 0.08 * len(line):
            del words[first:]  # nobody sings that fast: an earlier line said once more
        elif line:
            words[-1]["last"] = True
    words = [w for w in words if len(w["word"]) <= 40]  # one endless "aaaa"
    return [] if _text(words) in POLITE else _without_loops(words)


def best_reading(readings: List[List[Word]], piece: Tuple[int, int], parts: List[Tuple[int, int]]) -> List[Word]:
    """The reading that is surest, leaves the least singing without words and is most like the others."""
    start, end = piece
    sung = np.zeros(end - start, bool)
    for a, b in parts:
        sung[max(0, a - start):max(0, b - start)] = True
    best, best_score = [], 0.0
    for i, words in enumerate(readings):
        if not words:
            continue
        read = np.zeros(end - start, bool)
        for w in words:
            read[max(0, int(w["start"] * 100) - start):max(0, int(w["end"] * 100) - start)] = True
        filled = (sung & read).sum() / max(1, sung.sum())
        sure = float(np.mean([w["sure"] for w in words]))
        others = [SequenceMatcher(None, _text(words), _text(o), autojunk=False).ratio() for j, o in enumerate(readings) if j != i]
        alike = float(np.mean(others)) if others else 1.0
        if sure < 0.35 or (sure < 0.65 and alike < 0.4):
            continue  # a guess that nothing supports
        score = sure * (0.4 + 0.6 * min(1.0, filled / 0.8)) + 0.5 * alike + (0.03 if i == 0 else 0)
        if score > best_score:
            best, best_score = words, score
    return _with_missing(best, readings) if best else best


def _with_missing(best: List[Word], readings: List[List[Word]]) -> List[Word]:
    """A reading may skip a line that another one heard clearly, such as the second of two equal ones."""
    for other in readings:
        if other is best:
            continue
        limits = [(None, best[0]["start"])] + [(a["end"], b["start"]) for a, b in zip(best, best[1:])] + [(best[-1]["end"], None)]
        for after, before in limits:
            if after is not None and before is not None and before - after < 1.2:
                continue
            new = [w for w in other if (after is None or w["start"] >= after - 0.15) and (before is None or w["end"] <= before + 0.15)]
            if len({_key(w["word"]) for w in new}) >= 2 and np.mean([w["sure"] for w in new]) >= 0.7:
                best = sorted(best + [{**w, "last": w["last"] or w is new[-1]} for w in new], key=lambda w: w["start"])
    return best


def to_lines(words: List[Word]) -> List[Dict]:
    """Lines as Whisper wrote them, also split at rests and after sentences."""
    lines, line = [], []
    for i, w in enumerate(words):
        line.append(w)
        after = words[i + 1] if i + 1 < len(words) else None
        if (
            after is None or after["start"] - w["end"] > 0.8
            or (len(line) >= 3 and (w["last"] or w["word"][-1] in ".!?…"))
            or (len(line) >= 7 and w["word"][-1] in ",;:")
        ):
            timed = [{"start": round(float(x["start"]), 3), "end": round(float(x["end"]), 3), "word": x["word"]} for x in line]
            lines.append({"start": timed[0]["start"], "end": timed[-1]["end"], "text": " ".join(x["word"] for x in line), "words": timed})
            line = []
    return lines


def _loud(y: np.ndarray) -> np.ndarray:
    """Every phrase at the same level, so quiet verses are heard as well as choruses."""
    peak = float(np.percentile(np.abs(y), 99.5)) + 1e-6
    return np.clip(y * min(0.5 / peak, 20.0), -1, 1).astype(np.float32)


def detect_language(model, voice: np.ndarray) -> Optional[str]:
    """Listens to the singing only: the first 30 s of a song are often without words. None if nobody sings."""
    parts, _ = sung_parts(voice)
    if not parts:
        return None
    sung = np.concatenate([voice[a * STEP:b * STEP] for a, b in parts])
    return model.detect_language(_loud(sung), language_detection_segments=6)[0]


def recognize(
    model, voice: np.ndarray, band: Optional[np.ndarray], language: Optional[str] = None,
    progress: Callable[[float], None] = lambda done: None, readings: int = 3,
) -> Tuple[List[Dict], str]:
    """Lines with timed words, and the language. `voice` and `band` are 16 kHz mono; progress(0..1) may raise to stop."""
    parts, level = sung_parts(voice)
    pieces = phrases(parts, level)
    if not pieces:
        return [], language or "unknown"
    language = language or detect_language(model, voice)
    mixes = [voice + share * band for share in BAND[:readings]] if band is not None else [voice]
    words: List[Word] = []
    for n, (start, end) in enumerate(pieces):
        first = max(0, start - 30)
        heard = []
        for mix in mixes:
            progress(n / len(pieces))
            segments, _ = model.transcribe(
                _loud(mix[first * STEP:(end + 40) * STEP]), language=language, word_timestamps=True,
                condition_on_previous_text=False, temperature=[0.0, 0.3, 0.6],
            )
            heard.append(tidy(segments, first / 100))
        for w in best_reading(heard, (start, end), parts):
            if words and w["start"] < words[-1]["end"]:
                if _key(w["word"]) == _key(words[-1]["word"]) and w["start"] < words[-1]["end"] - 0.05:
                    continue  # heard on both sides of a cut
                w = {**w, "start": words[-1]["end"], "end": max(w["end"], words[-1]["end"] + 0.05)}
            words.append(w)
    return to_lines(words), language


def load_voice_and_band(stems: List[str], find: Callable[[str], Path]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    import librosa

    voice, _ = librosa.load(str(find("vocals")), sr=SR, mono=True)
    band = np.zeros_like(voice)
    for name in stems:
        if name == "vocals" or not find(name).exists():
            continue
        y, _ = librosa.load(str(find(name)), sr=SR, mono=True)
        n = min(len(y), len(band))
        band[:n] += y[:n]
    return voice.astype(np.float32), band.astype(np.float32) if band.any() else None
