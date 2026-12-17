"""
StemVision v2 — Local FastAPI Backend Server
Serves the Studio Web UI and runs 100% local AI models (Demucs + Basic Pitch + Faster-Whisper).
"""

import json
import re
import shutil
import threading
import traceback
import uuid
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from pipeline import BASE_DIR, analyze_clean_drums, get_hardware_info, run_full_pipeline

PROJECTS_DIR = BASE_DIR / "projects"
STATIC_DIR = BASE_DIR / "static"
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="StemVision v2 Local AI Studio")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job tracker
JOBS: Dict[str, Dict] = {}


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
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(str(idx))


@app.get("/api/system")
def api_system():
    return get_hardware_info()


@app.get("/api/projects")
def api_list_projects():
    items = []
    for p in sorted(PROJECTS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not p.is_dir():
            continue
        meta_file = p / "analysis.json"
        if meta_file.exists():
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                items.append({
                    "id": data.get("id", p.name),
                    "filename": data.get("filename", p.name),
                    "created_at": data.get("created_at", ""),
                    "duration": data.get("duration", 0),
                    "bpm": data.get("bpm", 0),
                    "key": data.get("key", ""),
                    "stems": data.get("stems", []),
                    "demucs_model": data.get("demucs_model", ""),
                    "whisper_model": data.get("whisper_model", ""),
                    "elapsed_sec": data.get("elapsed_sec", 0),
                })
            except Exception:
                pass
    return {"projects": items}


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
    shutil.rmtree(pdir, ignore_errors=True)
    return {"deleted": pid}


@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...),
    demucs_model: str = Form("htdemucs_6s"),
    whisper_model: str = Form("small"),
    language: str = Form("auto"),
    use_gpu: bool = Form(True),
    ui_lang: str = Form("en"),
):
    if demucs_model not in ("htdemucs_6s", "htdemucs"):
        demucs_model = "htdemucs_6s"
    if whisper_model not in ("tiny", "base", "small", "medium", "large-v3-turbo"):
        whisper_model = "small"

    job_id = uuid.uuid4().hex[:12]
    pdir = PROJECTS_DIR / job_id
    pdir.mkdir(parents=True, exist_ok=True)

    orig_name = file.filename or "audio.mp3"
    ext = Path(orig_name).suffix.lower() or ".mp3"
    upload_path = pdir / f"upload{ext}"

    with open(upload_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    uk = (ui_lang == "uk")
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "running",
        "progress": 2,
        "message": (
            f"Файл «{orig_name}» отримано, запуск локального AI-пайплайну..."
            if uk else f"Received '{orig_name}', starting local AI pipeline..."
        ),
        "project_id": job_id,
        "error": None,
    }

    def _worker():
        def cb(pct: float, msg: str):
            JOBS[job_id]["progress"] = round(float(pct), 1)
            JOBS[job_id]["message"] = msg

        try:
            run_full_pipeline(
                input_path=upload_path,
                project_dir=pdir,
                original_filename=orig_name,
                demucs_model=demucs_model,
                whisper_model=whisper_model,
                language=language,
                use_gpu=use_gpu,
                progress_cb=cb,
                ui_lang=ui_lang,
            )
            try:
                upload_path.unlink(missing_ok=True)
            except Exception:
                pass
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["progress"] = 100
        except Exception as e:
            traceback.print_exc()
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(e)
            JOBS[job_id]["message"] = f"Помилка: {e}" if uk else f"Error: {e}"

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str):
    jid = _safe_id(job_id)
    if jid not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[jid]


class LyricsUpdate(BaseModel):
    lyrics: List[Dict]


@app.post("/api/projects/{project_id}/lyrics")
def api_update_lyrics(project_id: str, payload: LyricsUpdate):
    pid = _safe_id(project_id)
    pdir = PROJECTS_DIR / pid
    meta_file = pdir / "analysis.json"
    if not meta_file.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    data = json.loads(meta_file.read_text(encoding="utf-8"))
    data["lyrics"] = payload.lyrics
    meta_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    # Regenerate LRC
    lrc_lines = []
    for ln in payload.lyrics:
        t = float(ln.get("start", 0))
        mm = int(t // 60)
        ss = t % 60
        lrc_lines.append(f"[{mm:02d}:{ss:05.2f}] {ln.get('text', '')}")
    (pdir / "lyrics.lrc").write_text("\n".join(lrc_lines), encoding="utf-8")
    return {"ok": True}


@app.post("/api/projects/{project_id}/reanalyze-drums")
def api_reanalyze_drums(project_id: str):
    pid = _safe_id(project_id)
    pdir = PROJECTS_DIR / pid
    meta_file = pdir / "analysis.json"
    drums_wav = pdir / "stems" / "drums.wav"
    if not meta_file.exists() or not drums_wav.exists():
        raise HTTPException(status_code=404, detail="Project or drums stem not found")
    data = json.loads(meta_file.read_text(encoding="utf-8"))
    drums_hits, bpm, first_beat = analyze_clean_drums(drums_wav, pdir / "midi" / "drums.mid")
    data["drums"] = drums_hits
    data["bpm"] = bpm
    data["first_beat"] = first_beat
    meta_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return JSONResponse(data)


@app.get("/api/projects/{project_id}/audio/{stem_name}")
def api_stream_stem(project_id: str, stem_name: str):
    pid = _safe_id(project_id)
    sname = _safe_stem(stem_name)
    mp3 = PROJECTS_DIR / pid / "stems" / f"{sname}.mp3"
    wav = PROJECTS_DIR / pid / "stems" / f"{sname}.wav"
    if mp3.exists():
        return FileResponse(str(mp3), media_type="audio/mpeg")
    if wav.exists():
        return FileResponse(str(wav), media_type="audio/wav")
    raise HTTPException(status_code=404, detail="Stem audio not found")


@app.get("/api/projects/{project_id}/export/wav/{stem_name}")
def api_export_wav(project_id: str, stem_name: str):
    pid = _safe_id(project_id)
    sname = _safe_stem(stem_name)
    wav = PROJECTS_DIR / pid / "stems" / f"{sname}.wav"
    if not wav.exists():
        raise HTTPException(status_code=404, detail="WAV not found")
    return FileResponse(str(wav), media_type="audio/wav", filename=f"{pid}_{sname}.wav")


@app.get("/api/projects/{project_id}/export/midi/{stem_name}")
def api_export_midi(project_id: str, stem_name: str):
    pid = _safe_id(project_id)
    sname = _safe_stem(stem_name)
    mid = PROJECTS_DIR / pid / "midi" / f"{sname}.mid"
    if not mid.exists():
        raise HTTPException(status_code=404, detail="MIDI not found")
    return FileResponse(str(mid), media_type="audio/midi", filename=f"{pid}_{sname}.mid")


@app.get("/api/projects/{project_id}/export/lrc")
def api_export_lrc(project_id: str):
    pid = _safe_id(project_id)
    lrc = PROJECTS_DIR / pid / "lyrics.lrc"
    if not lrc.exists():
        raise HTTPException(status_code=404, detail="LRC not found")
    return FileResponse(str(lrc), media_type="text/plain; charset=utf-8", filename=f"{pid}_lyrics.lrc")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
