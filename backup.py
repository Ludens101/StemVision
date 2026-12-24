"""
Backups: songs with their audio and everything edited, as one file for safekeeping or another computer.

A .stemvision file is a ZIP with
    stemvision.json                 {"format": 1, "songs": [{"id", "folder", "settings"}]}
    songs/<id>/analysis.json        notes, chords, lyrics, sections, names, ...
    songs/<id>/stems/<part>.flac    MIDI and LRC files are written again from the analysis
"""

import io
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import soundfile as sf

from pipeline import format_lrc, stem_file, write_json_atomic, write_midi_files

FORMAT = 1
PARTS = {"vocals", "guitar", "bass", "drums", "piano", "other"}
SETTINGS = {"perBar": (2, 7), "phase": (0, 6), "shift": (-7, 7), "feel": (0, 3)}  # what the browser remembers per song
MAX_JSON = 200_000_000


class BackupError(ValueError):
    """The file cannot be restored. The message is for the user."""


class _Pipe:
    """Collects what the ZIP writes, so it can be sent on while the rest is still being made."""

    def __init__(self):
        self.parts: List[bytes] = []

    def write(self, data) -> int:
        self.parts.append(bytes(data))
        return len(data)

    def flush(self):
        pass

    def take(self) -> bytes:
        data, self.parts = b"".join(self.parts), []
        return data


def clean_settings(raw) -> Dict:
    if not isinstance(raw, dict):
        return {}
    return {k: raw[k] for k, (low, high) in SETTINGS.items() if type(raw.get(k)) is int and low <= raw[k] <= high}


def _stem_as_flac(stems_dir: Path, name: str) -> Optional[bytes]:
    path = stem_file(stems_dir, name)
    if not path.exists():
        return None
    if path.suffix == ".flac":
        return path.read_bytes()
    audio, sr = sf.read(str(path), dtype="int16", always_2d=True)
    out = io.BytesIO()
    sf.write(out, audio, sr, subtype="PCM_16", format="FLAC")
    return out.getvalue()


def write_backup(projects_dir: Path, songs: List[Dict]) -> Iterator[bytes]:
    """Yields the file piece by piece. songs: [{"id", "folder", "settings"}]"""
    pipe = _Pipe()
    with zipfile.ZipFile(pipe, "w", zipfile.ZIP_STORED) as z:
        z.writestr("stemvision.json", json.dumps({"format": FORMAT, "songs": songs}, ensure_ascii=False))
        for song in songs:
            pdir = projects_dir / song["id"]
            analysis = (pdir / "analysis.json").read_bytes()
            z.writestr(f"songs/{song['id']}/analysis.json", analysis, zipfile.ZIP_DEFLATED)
            yield pipe.take()
            for name in json.loads(analysis)["stems"]:
                audio = _stem_as_flac(pdir / "stems", name)
                if audio:
                    z.writestr(f"songs/{song['id']}/stems/{name}.flac", audio)
                    yield pipe.take()
    yield pipe.take()


def _read_json(z: zipfile.ZipFile, name: str):
    def _no(value):
        raise ValueError(f"{value} is not a number")

    if z.getinfo(name).file_size > MAX_JSON:
        raise ValueError(f"{name} is too large")
    return json.loads(z.read(name).decode("utf-8"), parse_constant=_no)


def _read_analysis(z: zipfile.ZipFile, song_id: str) -> Dict:
    data = _read_json(z, f"songs/{song_id}/analysis.json")
    stems = data["stems"]
    good = (
        stems and set(stems) <= PARTS and len(set(stems)) == len(stems)
        and isinstance(data["filename"], str) and data["duration"] > 0
        and isinstance(data["notes"], dict) and all(isinstance(n, list) for n in data["notes"].values())
    )
    if not good:
        raise ValueError("unexpected content")
    return data


def read_backup(path: Path) -> List[Dict]:
    """What is inside: [{"id", "folder", "settings", "filename", "title", "artist"}]. Raises BackupError."""
    try:
        with zipfile.ZipFile(path) as z:
            head = _read_json(z, "stemvision.json")
            if head["format"] > FORMAT:
                raise BackupError("This backup was made by a newer version of StemVision")
            songs = []
            for song in head["songs"]:
                if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", song["id"]):
                    raise ValueError("bad song id")
                data = _read_analysis(z, song["id"])
                folder = song.get("folder")
                songs.append({
                    "id": song["id"],
                    "folder": folder.strip()[:60] or None if isinstance(folder, str) else None,
                    "settings": clean_settings(song.get("settings")),
                    **{k: str(data.get(k) or "") for k in ("filename", "title", "artist")},
                })
            if not songs or len({s["id"] for s in songs}) != len(songs):
                raise ValueError("no songs, or one twice")
            return songs
    except BackupError:
        raise
    except Exception as e:
        raise BackupError("This file is damaged or is not a StemVision backup") from e


def unpacked_size(path: Path) -> int:
    with zipfile.ZipFile(path) as z:
        return sum(i.file_size for i in z.infolist())


def restore_song(path: Path, song_id: str, new_id: str, work_dir: Path, target: Path):
    """
    Unpacks one song into work_dir and moves it to target, which must not exist, only once it is complete.
    Takes nothing but the files named above from the ZIP, and never uses a path that is written inside it.
    """
    try:
        (work_dir / "stems").mkdir(parents=True)
        with zipfile.ZipFile(path) as z:
            data = _read_analysis(z, song_id)
            for name in data["stems"]:
                out = work_dir / "stems" / f"{name}.flac"
                with z.open(f"songs/{song_id}/stems/{name}.flac") as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)  # also compares the checksum
                if sf.info(str(out)).format != "FLAC":
                    raise ValueError(f"{name} is not FLAC audio")
        data["id"] = new_id
        data["copy"] = new_id != song_id  # shown in the library, to tell the two apart
        data["midi_files"] = write_midi_files(work_dir, data)
        if data.get("lyrics"):
            (work_dir / "lyrics.lrc").write_text(format_lrc(data["lyrics"]), encoding="utf-8")
        write_json_atomic(work_dir / "analysis.json", data)
        work_dir.rename(target)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
