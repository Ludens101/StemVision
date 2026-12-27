"""
StemVision v2 — Local FastAPI Backend Server
Serves the Studio Web UI and runs 100% local AI models (Demucs + Basic Pitch + Faster-Whisper).
"""

import io
import json
import mimetypes
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Callable, Dict, List, Literal, Optional, Tuple
from urllib.parse import quote, urlsplit

import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field, model_validator, field_validator

import roformer
from backing import make_backing_track
from backup import BackupError, clean_settings, read_backup, restore_song, unpacked_size, write_backup
from sections import find_sections
from pipeline import (
    BASE_DIR,
    DRUM_MIDI,
    MODELS_CACHE,
    SEPARATORS,
    build_midi,
    format_lrc,
    get_hardware_info,
    midi_to_name,
    retranscribe_project,
    run_full_pipeline,
    shrink_stem,
    stem_file,
    transcribe_lyrics,
    write_json_atomic,
    write_midi_files,
)

PROJECTS_DIR = Path(os.environ.get("STEMVISION_PROJECTS") or BASE_DIR / "projects")
PORT = int(os.environ.get("STEMVISION_PORT") or 8000)
STATIC_DIR = BASE_DIR / "static"
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

# Some Windows installs register .js as text/plain, and browsers refuse to run modules served that way
mimetypes.add_type("text/javascript", ".js")

app = FastAPI(title="StemVision v2 Local AI Studio")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


@app.middleware("http")
async def local_only(request: Request, call_next):
    """
    There is no login, so only this app's own pages may talk to the API. Without this, any website
    open in the same browser could read, change or delete the projects.
    """
    host = re.sub(r":\d+$", "", request.headers.get("host", ""))
    origin = request.headers.get("origin")
    if host not in LOCAL_HOSTS or (origin and urlsplit(origin).netloc != request.headers.get("host")):
        return JSONResponse({"detail": "Only local access is allowed"}, status_code=403)
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"  # revalidate, so an updated UI is picked up at once
    return response


# In-memory job tracker. Jobs run one at a time: two songs on the GPU together run out of memory.
JOBS: Dict[str, Dict] = {}
JOB_QUEUE = ThreadPoolExecutor(max_workers=1)
PROJECT_LOCK = threading.Lock()  # guards read-modify-write of analysis.json


class JobCancelled(Exception):
    pass


def _refuse_if_busy(pid: str):
    if any(j["project_id"] == pid and j["status"] in ("queued", "running") for j in list(JOBS.values())):
        raise HTTPException(status_code=409, detail="This project is still being analyzed")


def _start_job(
    job_id: str, project_id: str, kind: str, filename: str, ui_lang: str, message: str,
    work: Callable[[Callable[[float, str], None]], None],
    on_failure: Optional[Callable[[], None]] = None,
    songs: Optional[List[str]] = None,
):
    """Queues work(progress). progress(percent, message) raises once the user has cancelled the job."""
    uk = (ui_lang == "uk")
    job = JOBS[job_id] = {
        "job_id": job_id,
        "project_id": project_id,
        "songs": songs or [],
        "kind": kind,
        "filename": filename,
        "status": "queued",
        "progress": 2,
        "message": message,
        "created": time.time(),
        "cancelled": False,
        "error": None,
    }

    def _progress(pct: float, msg: str):
        if job["cancelled"]:
            raise JobCancelled("Скасовано" if uk else "Cancelled")
        job["progress"] = round(float(pct), 1)
        job["message"] = msg

    def _worker():
        try:
            _progress(3, "Запуск локального AI-пайплайну..." if uk else "Starting local AI pipeline...")
            job["status"] = "running"
            work(_progress)
            job["progress"] = 100
            job["status"] = "done"
        except Exception as e:
            if not isinstance(e, JobCancelled):
                traceback.print_exc()
            if on_failure:
                on_failure()
            job["error"] = str(e)
            job["message"] = f"Помилка: {e}" if uk else f"Error: {e}"
            job["status"] = "error"

    JOB_QUEUE.submit(_worker)


def _safe_id(raw: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{4,64}", raw):
        raise HTTPException(status_code=400, detail="Invalid ID")
    return raw


def _safe_stem(raw: str) -> str:
    if not re.fullmatch(r"[a-z0-9_]{2,20}", raw):
        raise HTTPException(status_code=400, detail="Invalid stem name")
    return raw


@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "studio" / "index.html"))


@app.get("/api/system")
def api_system():
    return {**get_hardware_info(), "best_ready": roformer.is_downloaded(MODELS_CACHE)}


_SUMMARIES: Dict[str, Tuple[int, Dict]] = {}


def _project_summary(meta_file: Path) -> Dict:
    """analysis.json holds every note of the song, so parse it again only after it changed."""
    mtime = meta_file.stat().st_mtime_ns
    cached = _SUMMARIES.get(str(meta_file))
    if cached and cached[0] == mtime:
        return cached[1]
    data = json.loads(meta_file.read_text(encoding="utf-8"))
    name = meta_file.parent.name
    summary = {
        "id": data.get("id", name),
        "filename": data.get("filename", name),
        "title": data.get("title", ""),
        "artist": data.get("artist", ""),
        "copy": data.get("copy", False),
        "created_at": data.get("created_at", ""),
        "duration": data.get("duration", 0),
        "bpm": data.get("bpm", 0),
        "key": data.get("key", ""),
        "stems": data.get("stems", []),
        "demucs_model": data.get("demucs_model", ""),
        "whisper_model": data.get("whisper_model", ""),
        "elapsed_sec": data.get("elapsed_sec", 0),
    }
    _SUMMARIES[str(meta_file)] = (mtime, summary)
    return summary


def _disk_use(pdir: Path) -> Dict:
    """Bytes on disk, and roughly how many of them shrinking would free."""
    sizes = {f: f.stat().st_size for f in pdir.rglob("*") if f.is_file()}
    wav = sum(n for f, n in sizes.items() if f.suffix == ".wav")
    mp3 = sum(n for f, n in sizes.items() if f.suffix == ".mp3")
    return {"size": sum(sizes.values()), "can_free": round(wav * 0.7 + mp3) if wav else 0}


def _read_folders() -> Dict:
    """The library's folders, kept apart from the songs: {"folders": [{id, name}], "songs": {song id: folder id}}"""
    path = PROJECTS_DIR / "folders.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"folders": [], "songs": {}}


def _change_folders(change: Callable[[Dict], None]):
    with PROJECT_LOCK:
        data = _read_folders()
        change(data)
        write_json_atomic(PROJECTS_DIR / "folders.json", data)


def _find_folder(data: Dict, folder_id: str) -> Dict:
    folder = next((f for f in data["folders"] if f["id"] == folder_id), None)
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found")
    return folder


def _put_in_folder(pid: str, folder_id: Optional[str]):
    """Folders exist only in the library: no file on disk moves. None takes the song out of its folder."""
    def _move(data: Dict):
        data["songs"].pop(pid, None)
        if folder_id:
            data["songs"][pid] = _find_folder(data, folder_id)["id"]

    _change_folders(_move)


def _put_in_named_folder(pid: str, name: str):
    def _move(data: Dict):
        folder = next((f for f in data["folders"] if f["name"].casefold() == name.casefold()), None)
        if not folder:
            folder = {"id": uuid.uuid4().hex[:12], "name": name}
            data["folders"].append(folder)
        data["songs"][pid] = folder["id"]

    _change_folders(_move)


def _forget_folder(pid: str):
    """For a song that is gone. That must not fail because of the folders."""
    try:
        if pid in _read_folders()["songs"]:
            _put_in_folder(pid, None)
    except Exception as e:
        print(f"[Could not take {pid} out of its folder]: {e}")


class FolderName(BaseModel):
    name: str = Field(max_length=60)

    @field_validator("name")
    @classmethod
    def _not_blank(cls, name: str) -> str:
        if not name.strip():
            raise ValueError("A folder needs a name")
        return name.strip()


@app.post("/api/folders")
def api_create_folder(payload: FolderName):
    folder = {"id": uuid.uuid4().hex[:12], "name": payload.name}
    _change_folders(lambda data: data["folders"].append(folder))
    return folder


@app.post("/api/folders/{folder_id}")
def api_rename_folder(folder_id: str, payload: FolderName):
    _change_folders(lambda data: _find_folder(data, folder_id).update(name=payload.name))
    return {"id": folder_id, "name": payload.name}


@app.delete("/api/folders/{folder_id}")
def api_delete_folder(folder_id: str):
    """Removes only the folder. Its songs stay in the library, outside any folder."""
    def _remove(data: Dict):
        data["folders"].remove(_find_folder(data, folder_id))
        data["songs"] = {pid: f for pid, f in data["songs"].items() if f != folder_id}

    _change_folders(_remove)
    return {"deleted": folder_id}


class SongFolder(BaseModel):
    folder: Optional[str] = None


@app.post("/api/projects/{project_id}/folder")
def api_move_to_folder(project_id: str, payload: SongFolder):
    pid = _safe_id(project_id)
    if not (PROJECTS_DIR / pid / "analysis.json").exists():
        raise HTTPException(status_code=404, detail="Project not found")
    _put_in_folder(pid, payload.folder)
    return {"folder": payload.folder}


@app.get("/api/projects")
def api_list_projects():
    try:
        library = _read_folders()
    except Exception as e:  # the songs matter more than how they are sorted
        print(f"[folders.json is unreadable, showing all songs without folders]: {e}")
        library = {"folders": [], "songs": {}}
    items = []
    for meta_file in PROJECTS_DIR.glob("*/analysis.json"):
        if meta_file.parent.name.startswith("."):
            continue
        try:
            items.append({**_project_summary(meta_file), **_disk_use(meta_file.parent), "folder": library["songs"].get(meta_file.parent.name)})
        except Exception as e:
            print(f"[Skipping unreadable project {meta_file.parent.name}]: {e}")
    items.sort(key=lambda x: x["created_at"], reverse=True)
    return {"projects": items, "folders": library["folders"]}


@app.get("/api/projects/{project_id}")
def api_get_project(project_id: str):
    pid = _safe_id(project_id)
    meta_file = PROJECTS_DIR / pid / "analysis.json"
    if not meta_file.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    return JSONResponse(json.loads(meta_file.read_text(encoding="utf-8")))


@app.delete("/api/projects/{project_id}")
def api_delete_project(project_id: str):
    pid = _safe_id(project_id)
    pdir = PROJECTS_DIR / pid
    if not pdir.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    _refuse_if_busy(pid)
    # Rename first: Windows refuses that while a file inside is in use, so nothing is half-deleted
    trash = PROJECTS_DIR / f".deleted-{pid}"
    try:
        pdir.rename(trash)
    except OSError as e:
        raise HTTPException(status_code=409, detail="A file of this project is in use. Try again in a moment.") from e
    shutil.rmtree(trash, ignore_errors=True)
    _forget_folder(pid)
    return {"deleted": pid}


WHISPER_MODELS = ("auto", "tiny", "base", "small", "medium", "large-v3-turbo", "large-v3")


@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...),
    demucs_model: str = Form("htdemucs_6s"),
    whisper_model: str = Form("auto"),
    language: str = Form("auto"),
    use_gpu: bool = Form(True),
    ui_lang: str = Form("en"),
    folder: str = Form(""),
):
    if demucs_model not in SEPARATORS:
        demucs_model = "htdemucs_6s"
    if whisper_model not in WHISPER_MODELS:
        whisper_model = "auto"
    if not re.fullmatch(r"auto|[a-z]{2,3}", language):
        language = "auto"

    job_id = uuid.uuid4().hex[:12]
    pdir = PROJECTS_DIR / job_id
    pdir.mkdir(parents=True, exist_ok=True)

    orig_name = file.filename or "audio.mp3"
    ext = Path(orig_name).suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", ext):
        ext = ".bin"  # FFmpeg detects the format from the content
    upload_path = pdir / f"upload{ext}"

    with open(upload_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    if folder:
        try:
            _put_in_folder(job_id, folder)
        except Exception as e:  # e.g. deleted meanwhile: the song still gets analyzed
            print(f"[Song added outside of folder {folder}]: {e}")

    def _give_up():
        shutil.rmtree(pdir, ignore_errors=True)  # unfinished stems would sit on disk unseen
        _forget_folder(job_id)

    def _work(progress):
        run_full_pipeline(
            input_path=upload_path,
            project_dir=pdir,
            original_filename=orig_name,
            demucs_model=demucs_model,
            whisper_model=whisper_model,
            language=language,
            use_gpu=use_gpu,
            progress_cb=progress,
            ui_lang=ui_lang,
        )
        try:
            upload_path.unlink(missing_ok=True)
        except OSError:
            pass

    _start_job(
        job_id, job_id, "analyze", orig_name, ui_lang,
        f"Файл «{orig_name}» отримано, очікує в черзі..."
        if ui_lang == "uk" else f"Received '{orig_name}', waiting in the queue...",
        _work,
        on_failure=_give_up,
    )
    return {"job_id": job_id}


def _update_project(pdir: Path, change: Callable[[Dict], Dict]) -> Dict:
    """Merges change(saved data) into what is saved now, so edits made meanwhile are kept."""
    meta_file = pdir / "analysis.json"
    with PROJECT_LOCK:
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        data.update(change(data))
        data["midi_files"] = write_midi_files(pdir, data)
        write_json_atomic(meta_file, data)
    return data


class Again(BaseModel):
    songs: List[str] = Field(min_length=1, max_length=10000)
    notes: bool = True  # also drums, beats and chords
    lyrics: bool = True
    keep_edited: bool = True  # what was corrected by hand stays
    whisper_model: Literal[WHISPER_MODELS] = "auto"
    ui_lang: str = "en"


def _analyze_again(pid: str, order: Again, progress: Callable[[float, str], None]):
    """progress(0..1, what)"""
    uk = order.ui_lang == "uk"
    pdir = PROJECTS_DIR / pid
    data = json.loads((pdir / "analysis.json").read_text(encoding="utf-8"))
    missing = [s for s in data["stems"] if not stem_file(pdir / "stems", s).exists()]
    if missing:
        raise RuntimeError(f"бракує збереженого звуку: {', '.join(missing)}" if uk else f"saved audio is missing: {', '.join(missing)}")
    share = 0.5 if order.notes and order.lyrics else 1.0
    fresh, words = {}, None
    if order.notes:
        fresh = retranscribe_project(pdir, data, lambda pct, what: progress(share * pct / 100, what), order.ui_lang)
    if order.lyrics and not (order.keep_edited and data.get("lyrics_edited")):
        what = "Розпізнавання тексту пісні..." if uk else "Recognizing the lyrics..."
        progress(1 - share, what)
        language = data.get("language") if data.get("language") != "unknown" else None
        words, sung_in, used = transcribe_lyrics(
            pdir, data["stems"], order.whisper_model, language, True, lambda done: progress(1 - share + share * done, what)
        )

    def _merge(saved: Dict) -> Dict:
        merged = dict(fresh)
        if fresh:
            edited = saved.get("edited_parts", []) if order.keep_edited else []
            merged["notes"] = {**fresh["notes"], **{part: saved["notes"][part] for part in edited if part != "drums"}}
            merged |= {"edited_parts": edited, "chords_edited": False}
            if "drums" in edited:
                merged["drums"] = saved["drums"]
            if order.keep_edited and saved.get("chords_edited"):
                merged |= {"chords": saved["chords"], "chords_edited": True}
        if words and not (order.keep_edited and saved.get("lyrics_edited")):  # finding none keeps the old ones
            merged |= _new_lyrics(saved, words, sung_in, used)
        return merged

    saved = _update_project(pdir, _merge)
    if saved.get("lyrics"):
        (pdir / "lyrics.lrc").write_text(format_lrc(saved["lyrics"]), encoding="utf-8")


def _new_lyrics(saved: Dict, words: List[Dict], language: str, model: str) -> Dict:
    return {
        "lyrics": words, "language": language, "whisper_model": model, "lyrics_edited": False,
        "warnings": [w for w in saved.get("warnings", []) if w != "lyrics_failed"],
    }


@app.post("/api/again")
def api_analyze_again(order: Again):
    """Recognizes saved songs once more from their separated audio, one after another in a single job."""
    pids = list(dict.fromkeys(_safe_id(s) for s in order.songs))
    names = {}
    for pid in pids:
        if not (PROJECTS_DIR / pid / "analysis.json").exists():
            raise HTTPException(status_code=404, detail="Project not found")
        _refuse_if_busy(pid)
        names[pid] = _file_name_of(pid)
    if not (order.notes or order.lyrics):
        raise HTTPException(status_code=400, detail="Nothing to do")
    uk, many = order.ui_lang == "uk", len(pids) > 1
    job_id = uuid.uuid4().hex[:12]

    def _work(progress):
        failed = []
        for i, pid in enumerate(pids):
            JOBS[job_id]["project_id"] = pid  # the others can be edited or deleted meanwhile

            def _step(done: float, what: str):
                head = f"{i + 1} {'з' if uk else 'of'} {len(pids)}, {names[pid]}: " if many else ""
                progress(3 + 95 * (i + done) / len(pids), head + what)

            try:
                _analyze_again(pid, order, _step)
            except JobCancelled:
                raise
            except Exception as e:
                if not many:
                    raise
                traceback.print_exc()
                failed.append(names[pid])
        done = f"Пісень оновлено: {len(pids) - len(failed)}." if uk else f"Songs updated: {len(pids) - len(failed)}."
        if failed:
            done += (" Не вдалося оновити: " if uk else " Could not update: ") + ", ".join(failed) + "."
        progress(99, done)

    _start_job(
        job_id, "" if many else pids[0], "again", "" if many else names[pids[0]], order.ui_lang,
        "Очікує в черзі..." if uk else "Waiting in the queue...", _work, songs=pids,
    )
    return {"job_id": job_id, "songs": pids}


@app.post("/api/shrink")
def api_shrink(ui_lang: str = "en"):
    """Stores the audio of all saved songs as FLAC. Runs in the queue, so never while a song is analyzed."""
    if any(j["kind"] == "shrink" and j["status"] in ("queued", "running") for j in list(JOBS.values())):
        raise HTTPException(status_code=409, detail="This is already running")
    uk = ui_lang == "uk"

    def _work(progress):
        stems = [(p.parent, p.stem) for p in sorted(PROJECTS_DIR.glob("*/stems/*.wav")) if not p.parts[-3].startswith(".")]
        freed, failed = 0, 0
        for i, (folder, name) in enumerate(stems):
            progress(3 + 96 * i / len(stems), f"Зменшення файлів, {i + 1} з {len(stems)}..." if uk else f"Shrinking files, {i + 1} of {len(stems)}...")
            try:
                freed += shrink_stem(folder, name)
            except Exception as e:  # in use, deleted meanwhile, disk full: that file stays as it is
                print(f"[Not shrunk: {folder.parent.name}/{name}]: {e}")
                failed += 1
        done = f"Звільнено {freed / 1e6:.0f} МБ." if uk else f"Freed {freed / 1e6:.0f} MB."
        if failed:
            done += f" Не вдалося зменшити файлів: {failed}. Вони лишилися як були." if uk else f" {failed} files could not be shrunk and were left as they were."
        progress(99, done)

    job_id = uuid.uuid4().hex[:12]
    _start_job(job_id, "", "shrink", "", ui_lang, "Очікує в черзі..." if uk else "Waiting in the queue...", _work)
    return {"job_id": job_id}


@app.get("/api/jobs")
def api_list_jobs():
    """Unfinished jobs, oldest first, so a reloaded page can show them again."""
    active = [j for j in list(JOBS.values()) if j["status"] in ("queued", "running")]
    return {"jobs": sorted(active, key=lambda j: j["created"])}


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str):
    job = api_job_status(job_id)
    if job["status"] in ("queued", "running"):
        job["cancelled"] = True
    return job


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str):
    jid = _safe_id(job_id)
    if jid not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[jid]


class LyricWord(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)
    word: str


class LyricLine(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)
    text: str
    words: List[LyricWord] = []


def _save_fields(project_id: str, changes: Dict):
    """For what the user typed in: nothing else in the project depends on it."""
    meta_file = PROJECTS_DIR / _safe_id(project_id) / "analysis.json"
    if not meta_file.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    with PROJECT_LOCK:
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        data.update(changes)
        write_json_atomic(meta_file, data)


class SongName(BaseModel):
    title: str = Field("", max_length=200)  # empty: show the file name
    artist: str = Field("", max_length=200)


@app.post("/api/projects/{project_id}/name")
def api_rename(project_id: str, payload: SongName):
    name = {"title": payload.title.strip(), "artist": payload.artist.strip()}
    _save_fields(project_id, name)
    return name


class Section(BaseModel):
    """A named place such as a verse. It lasts until the next section starts."""
    start: float = Field(ge=0, allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=40)


class SectionsUpdate(BaseModel):
    sections: List[Section] = Field(max_length=200)


@app.get("/api/projects/{project_id}/suggest-sections")
def api_suggest_sections(
    project_id: str, per_bar: int = Query(4, ge=2, le=7), downbeat: Optional[float] = Query(None, ge=0, allow_inf_nan=False),
):
    """Where sections seem to start, and what they seem to be. Saves nothing."""
    pdir = PROJECTS_DIR / _safe_id(project_id)
    meta_file = pdir / "analysis.json"
    if not meta_file.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    data = json.loads(meta_file.read_text(encoding="utf-8"))
    return {"sections": find_sections(pdir, data, per_bar, downbeat)}


@app.post("/api/projects/{project_id}/sections")
def api_update_sections(project_id: str, payload: SectionsUpdate):
    sections = [s.model_dump() for s in sorted(payload.sections, key=lambda s: s.start)]
    _save_fields(project_id, {"sections": sections})
    return {"sections": sections}


class LyricsUpdate(BaseModel):
    lyrics: List[LyricLine]


@app.post("/api/projects/{project_id}/lyrics")
def api_update_lyrics(project_id: str, payload: LyricsUpdate):
    pid = _safe_id(project_id)
    pdir = PROJECTS_DIR / pid
    lyrics = [ln.model_dump() for ln in payload.lyrics]
    _save_fields(pid, {"lyrics": lyrics, "lyrics_edited": True})
    (pdir / "lyrics.lrc").write_text(format_lrc(lyrics), encoding="utf-8")
    return {"ok": True}


@app.post("/api/projects/{project_id}/lyrics/again")
def api_recognize_lyrics(
    project_id: str, whisper_model: str = "auto", language: str = Query("auto", pattern=r"^(auto|[a-z]{2,3})$"),
    use_gpu: bool = True, ui_lang: str = "en",
):
    """Reads the words once more from the saved audio and replaces the lyrics. Finding none keeps the old ones."""
    pid = _safe_id(project_id)
    pdir = PROJECTS_DIR / pid
    if not (pdir / "analysis.json").exists():
        raise HTTPException(status_code=404, detail="Project not found")
    if whisper_model not in WHISPER_MODELS:
        raise HTTPException(status_code=400, detail="Unknown model")
    _refuse_if_busy(pid)
    if not stem_file(pdir / "stems", "vocals").exists():
        raise HTTPException(status_code=409, detail="Saved audio is missing: vocals")
    data = json.loads((pdir / "analysis.json").read_text(encoding="utf-8"))
    uk = ui_lang == "uk"

    def _work(progress):
        def _step(done: float):
            progress(8 + 90 * done, "Розпізнавання тексту пісні..." if uk else "Recognizing the lyrics...")

        _step(0)
        lyrics, sung_in, used = transcribe_lyrics(pdir, data["stems"], whisper_model, language, use_gpu, _step)
        if not lyrics:
            raise RuntimeError("слів не знайдено, текст залишився як був" if uk else "no words were found, so the lyrics stay as they were")
        _save_fields(pid, _new_lyrics(data, lyrics, sung_in, used))
        (pdir / "lyrics.lrc").write_text(format_lrc(lyrics), encoding="utf-8")

    job_id = uuid.uuid4().hex[:12]
    _start_job(job_id, pid, "lyrics", data["filename"], ui_lang, "Очікує в черзі..." if uk else "Waiting in the queue...", _work)
    return {"job_id": job_id}


class Note(BaseModel):
    midi: int = Field(ge=0, le=127)
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)
    velocity: int = Field(90, ge=1, le=127)
    edited: bool = False  # made or changed by hand
    sharp: Optional[float] = Field(None, ge=0, le=1000)  # how clear its attack is in the audio
    string: Optional[int] = Field(None, ge=0, le=5)  # TAB line chosen by hand, 0 is the highest string

    @model_validator(mode="after")
    def _has_length(self):
        if self.end <= self.start:
            raise ValueError("A note must end after it starts")
        return self


class NotesUpdate(BaseModel):
    notes: List[Note] = Field(max_length=50000)


@app.post("/api/projects/{project_id}/notes/{part}")
def api_update_notes(project_id: str, part: str, payload: NotesUpdate):
    """Replaces the notes of one melodic part with the ones edited in the browser."""
    pid = _safe_id(project_id)
    pdir = PROJECTS_DIR / pid
    if not (pdir / "analysis.json").exists():
        raise HTTPException(status_code=404, detail="Project not found")
    notes = []
    for n in sorted(payload.notes, key=lambda n: (n.start, n.midi)):
        note = {"midi": n.midi, "note": midi_to_name(n.midi), "start": n.start, "end": n.end, "velocity": n.velocity}
        if n.edited:
            note["edited"] = True
        if n.sharp is not None:
            note["sharp"] = n.sharp
        if n.string is not None:
            note["string"] = n.string
        notes.append(note)

    def _merge(saved: Dict) -> Dict:
        if part == "drums" or part not in saved["stems"]:
            raise HTTPException(status_code=404, detail="This song has no such part")
        _refuse_if_busy(pid)  # a running transcription would overwrite these notes when it ends
        return {
            "notes": {**saved["notes"], part: notes},
            "edited_parts": sorted({*saved.get("edited_parts", []), part}),
        }

    data = _update_project(pdir, _merge)
    return {"midi_files": data["midi_files"], "edited_parts": data["edited_parts"]}


HitTimes = List[Annotated[float, Field(ge=0, allow_inf_nan=False)]]


class DrumsUpdate(BaseModel):
    drums: Dict[Literal["kick", "snare", "toms", "hihat", "ride", "crash"], Annotated[HitTimes, Field(max_length=50000)]]


@app.post("/api/projects/{project_id}/drums")
def api_update_drums(project_id: str, payload: DrumsUpdate):
    """Replaces all drum hits with the ones edited in the browser."""
    pid = _safe_id(project_id)
    pdir = PROJECTS_DIR / pid
    if not (pdir / "analysis.json").exists():
        raise HTTPException(status_code=404, detail="Project not found")
    drums = {piece: sorted(payload.drums.get(piece, [])) for piece in DRUM_MIDI}

    def _merge(saved: Dict) -> Dict:
        _refuse_if_busy(pid)  # a running transcription would overwrite these hits when it ends
        return {"drums": drums, "edited_parts": sorted({*saved.get("edited_parts", []), "drums"})}

    data = _update_project(pdir, _merge)
    return {"midi_files": data["midi_files"], "edited_parts": data["edited_parts"]}


class Chord(BaseModel):
    chord: str = Field(pattern=r"^(N\.C\.|[A-G]#?(m|5|7|m7|maj7|6|m6|sus2|sus4|add9|dim|aug|m7b5)?)$")
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)


class ChordsUpdate(BaseModel):
    chords: List[Chord] = Field(max_length=20000)


@app.post("/api/projects/{project_id}/chords")
def api_update_chords(project_id: str, payload: ChordsUpdate):
    pid = _safe_id(project_id)
    _refuse_if_busy(pid)  # a running transcription would overwrite these when it ends
    chords = [c.model_dump() for c in sorted(payload.chords, key=lambda c: c.start) if c.end > c.start]
    _save_fields(pid, {"chords": chords, "chords_edited": True})
    return {"chords_edited": True}


def _file_name_of(pid: str) -> str:
    """'My Song.mp3' -> 'My Song', or the artist and title given by hand"""
    try:
        song = _project_summary(PROJECTS_DIR / pid / "analysis.json")
        name = " - ".join(filter(None, (song["artist"], song["title"]))) if song["title"] else Path(song["filename"]).stem
    except Exception:
        name = pid
    return re.sub(r'[<>:"/|?*]+', "_", name)


def _download_name(pid: str, suffix: str) -> str:
    """'My Song.mp3' + 'bass.wav' -> 'My Song - bass.wav'"""
    return f"{_file_name_of(pid)} - {suffix}"


@app.get("/api/projects/{project_id}/audio/{stem_name}")
def api_stream_stem(project_id: str, stem_name: str):
    pid = _safe_id(project_id)
    sname = _safe_stem(stem_name)
    for end, kind in ((".mp3", "audio/mpeg"), (".flac", "audio/flac"), (".wav", "audio/wav")):
        path = PROJECTS_DIR / pid / "stems" / f"{sname}{end}"
        if path.exists():
            return FileResponse(str(path), media_type=kind)
    raise HTTPException(status_code=404, detail="Stem audio not found")


@app.get("/api/projects/{project_id}/export/wav/{stem_name}")
def api_export_wav(project_id: str, stem_name: str):
    pid = _safe_id(project_id)
    sname = _safe_stem(stem_name)
    path = stem_file(PROJECTS_DIR / pid / "stems", sname)
    if not path.exists():
        raise HTTPException(status_code=404, detail="WAV not found")
    name = _download_name(pid, f"{sname}.wav")
    if path.suffix == ".wav":
        return FileResponse(str(path), media_type="audio/wav", filename=name)
    audio, sr = sf.read(str(path), dtype="int16", always_2d=True)
    wav = io.BytesIO()
    sf.write(wav, audio, sr, subtype="PCM_16", format="WAV")
    return Response(
        wav.getvalue(), media_type="audio/wav",
        headers={"Content-Disposition": f"attachment; filename*=utf-8''{quote(name)}"},
    )


@app.get("/api/projects/{project_id}/export/midi/{stem_name}")
def api_export_midi(
    project_id: str,
    stem_name: str,
    per_bar: int = Query(4, ge=2, le=7),
    downbeat: Optional[float] = Query(None, ge=0, allow_inf_nan=False),
    transpose: int = Query(0, ge=-12, le=12),
):
    """Built on request, so the bars match the ones on screen: `downbeat` is the time of any bar line."""
    pid = _safe_id(project_id)
    sname = _safe_stem(stem_name)
    meta_file = PROJECTS_DIR / pid / "analysis.json"
    if not meta_file.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    data = json.loads(meta_file.read_text(encoding="utf-8"))
    if sname not in data.get("midi_files", []):
        raise HTTPException(status_code=404, detail="MIDI not found")
    buf = io.BytesIO()
    build_midi(data, sname, per_bar, downbeat, transpose).save(file=buf)
    key = f", {transpose:+d}" if transpose and sname != "drums" else ""
    name = quote(_download_name(pid, f"{sname}{key}.mid"))
    return Response(
        buf.getvalue(), media_type="audio/midi",
        headers={"Content-Disposition": f"attachment; filename*=utf-8''{name}"},
    )


class BackingTrack(BaseModel):
    gains: Dict[str, float]  # part -> volume; parts that are missing or 0 are left out
    speed: float = Field(1.0, ge=0.3, le=1.5)
    transpose: int = Field(0, ge=-12, le=12)  # semitones, drums excepted
    start: float = Field(0.0, ge=0, allow_inf_nan=False)
    end: Optional[float] = Field(None, ge=0, allow_inf_nan=False)
    clicks: Literal["none", "count", "all"] = "none"
    per_bar: int = Field(4, ge=2, le=7)
    downbeat: Optional[float] = Field(None, ge=0, allow_inf_nan=False)
    format: Literal["mp3", "wav"] = "mp3"


@app.post("/api/projects/{project_id}/export/backing")
def api_backing_track(project_id: str, order: BackingTrack):
    pid = _safe_id(project_id)
    pdir = PROJECTS_DIR / pid
    meta_file = pdir / "analysis.json"
    if not meta_file.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    data = json.loads(meta_file.read_text(encoding="utf-8"))
    gains = {s: min(2.0, order.gains[s]) for s in data["stems"] if order.gains.get(s, 0) > 0}
    if not gains:
        raise HTTPException(status_code=400, detail="Choose at least one part")
    if min(order.end if order.end is not None else data["duration"], data["duration"]) - order.start < 0.2:
        raise HTTPException(status_code=400, detail="This stretch is too short")
    missing = [s for s in gains if not stem_file(pdir / "stems", s).exists()]
    if missing:
        raise HTTPException(status_code=409, detail=f"Saved audio is missing: {', '.join(missing)}")

    folder = Path(tempfile.mkdtemp(prefix="stemvision-"))
    clean_up = BackgroundTask(shutil.rmtree, folder, ignore_errors=True)
    out = folder / f"track.{order.format}"
    try:
        make_backing_track(
            pdir, data, out, gains, order.speed, order.start, order.end, order.clicks, order.per_bar, order.downbeat,
            order.transpose)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    left_out = [s for s in data["stems"] if s not in gains]
    what = f"without {', '.join(left_out)}" if len(left_out) < len(gains) else ", ".join(gains)
    speed = f", {round(order.speed * 100)}%" if order.speed != 1 else ""
    speed += f", {order.transpose:+d}" if order.transpose else ""
    return FileResponse(
        str(out), media_type="audio/mpeg" if order.format == "mp3" else "audio/wav",
        filename=_download_name(pid, f"{what if left_out else 'all parts'}{speed}.{order.format}"), background=clean_up)


@app.get("/api/projects/{project_id}/export/lrc")
def api_export_lrc(project_id: str):
    pid = _safe_id(project_id)
    lrc = PROJECTS_DIR / pid / "lyrics.lrc"
    if not lrc.exists():
        raise HTTPException(status_code=404, detail="LRC not found")
    return FileResponse(str(lrc), media_type="text/plain; charset=utf-8", filename=_download_name(pid, "lyrics.lrc"))


@app.post("/api/backup")
def api_backup(songs: str = Form("[]"), settings: str = Form("{}")):
    """One file with the given songs (JSON list of ids; empty: all). A form post, so the browser streams it to disk."""
    try:
        wanted, remembered = json.loads(songs), json.loads(settings)
        ids = [_safe_id(str(pid)) for pid in wanted] or [p["id"] for p in api_list_projects()["projects"]]
        assert isinstance(remembered, dict)
    except (ValueError, TypeError, AssertionError) as e:
        raise HTTPException(status_code=400, detail="Bad request") from e
    if not ids or not all((PROJECTS_DIR / pid / "analysis.json").exists() for pid in ids):
        raise HTTPException(status_code=404, detail="Project not found")
    for pid in ids:
        data = json.loads((PROJECTS_DIR / pid / "analysis.json").read_text(encoding="utf-8"))
        if not all(stem_file(PROJECTS_DIR / pid / "stems", s).exists() for s in data["stems"]):
            raise HTTPException(status_code=409, detail=f"Saved audio is missing: {_file_name_of(pid)}")
    library = _read_folders()
    names = {f["id"]: f["name"] for f in library["folders"]}
    entries = [
        {"id": pid, "folder": names.get(library["songs"].get(pid)), "settings": clean_settings(remembered.get(pid))}
        for pid in ids
    ]
    name = _file_name_of(ids[0]) if wanted and len(ids) == 1 else f"StemVision {time.strftime('%Y-%m-%d')}"
    return StreamingResponse(
        write_backup(PROJECTS_DIR, entries), media_type="application/octet-stream",
        headers={"Content-Disposition": f"attachment; filename*=utf-8''{quote(name + '.stemvision')}"},
    )


def _uploaded_backup(token: str) -> Path:
    path = PROJECTS_DIR / f".restore-{token}"
    if not re.fullmatch(r"[0-9a-f]{12}", token) or not path.is_file():
        raise HTTPException(status_code=404, detail="Choose the backup file again")
    return path


@app.post("/api/restore")
def api_open_backup(file: UploadFile = File(...)):
    """First step: takes the file and tells what is in it. Nothing is restored yet."""
    token = uuid.uuid4().hex[:12]
    path = PROJECTS_DIR / f".restore-{token}"
    try:
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f, 1024 * 1024)
        songs = read_backup(path)
        if unpacked_size(path) * 1.05 > shutil.disk_usage(PROJECTS_DIR).free:
            raise HTTPException(status_code=507, detail="Not enough disk space")
    except BaseException as e:
        path.unlink(missing_ok=True)
        if isinstance(e, BackupError):
            raise HTTPException(status_code=400, detail=str(e)) from e
        raise
    return {"token": token, "songs": [{**s, "exists": (PROJECTS_DIR / s["id"]).exists()} for s in songs]}


class RestoreChoice(BaseModel):
    copies: bool = False  # songs that are here already: add a second copy, or leave them out


@app.post("/api/restore/{token}")
def api_restore(token: str, choice: RestoreChoice):
    """Second step: adds the songs. One that is in the library already is never changed."""
    path = _uploaded_backup(token)
    restored, skipped, failed = [], 0, []
    try:
        for i, song in enumerate(read_backup(path)):
            new_id = song["id"]
            if (PROJECTS_DIR / new_id).exists():
                if not choice.copies:
                    skipped += 1
                    continue
                new_id = uuid.uuid4().hex[:12]
            try:
                restore_song(path, song["id"], new_id, PROJECTS_DIR / f".restore-{token}-{i}", PROJECTS_DIR / new_id)
            except Exception as e:
                print(f"[Not restored: {song['filename']}]: {e}")
                failed.append(song["title"] or song["filename"])
                continue
            restored.append({"id": new_id, "settings": song["settings"]})
            if song["folder"]:
                try:
                    _put_in_named_folder(new_id, song["folder"])
                except Exception as e:  # the song itself is there
                    print(f"[{new_id} restored outside of its folder]: {e}")
    finally:
        path.unlink(missing_ok=True)
    return {"songs": restored, "skipped": skipped, "failed": failed}


@app.delete("/api/restore/{token}")
def api_cancel_restore(token: str):
    _uploaded_backup(token).unlink(missing_ok=True)
    return {"cancelled": token}


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn

    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            sys.exit(
                f"\n  StemVision cannot start: port {PORT} is already in use, most likely by StemVision itself.\n"
                "  Close its other window (or press Ctrl+C there), then start it again.\n"
            )

    for left in PROJECTS_DIR.glob(".restore-*"):  # from a restore that was never finished
        shutil.rmtree(left, ignore_errors=True) if left.is_dir() else left.unlink(missing_ok=True)

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="info"))
    if "--open" in sys.argv:

        def _open_when_ready():
            for _ in range(240):
                if server.started:
                    webbrowser.open(f"http://127.0.0.1:{PORT}")
                    return
                time.sleep(0.25)

        threading.Thread(target=_open_when_ready, daemon=True).start()
    server.run()
