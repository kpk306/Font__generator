"""FastAPI backend: template download, scan upload, font + preview download."""
import json
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .fontbuilder import build_font, clean_family_name, render_preview
from .pipeline import ScanError, process_scan
from .template import build_template_pdf

MAX_UPLOAD = 25 * 1024 * 1024
JOB_TTL_SECONDS = 60 * 60
JOBS_DIR = Path(tempfile.gettempdir()) / "handwriting-font-jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")

app = FastAPI(title="Handwriting Font Generator")


def _sweep_old_jobs():
    cutoff = time.time() - JOB_TTL_SECONDS
    for d in JOBS_DIR.iterdir():
        try:
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


@app.get("/api/template.pdf")
def template_pdf():
    return Response(
        build_template_pdf(),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="handwriting-template.pdf"'},
    )


def _build(data: bytes, family: str, threshold: int):
    cells, _rect = process_scan(data, ink_threshold=threshold)
    result = build_font(cells, family)
    return result, render_preview(result.ttf)


@app.post("/api/generate")
async def generate(
    file: UploadFile = File(...),
    family: str = Form("My Handwriting"),
    threshold: int = Form(150),
):
    _sweep_old_jobs()
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File is too large (25 MB max).")
    if not data:
        raise HTTPException(422, "The uploaded file is empty.")
    threshold = max(60, min(230, threshold))
    family = clean_family_name(family)
    try:
        result, preview = await run_in_threadpool(_build, data, family, threshold)
    except (ScanError, ValueError) as e:
        raise HTTPException(422, str(e))

    job_id = uuid.uuid4().hex
    job = JOBS_DIR / job_id
    job.mkdir()
    (job / "font.ttf").write_bytes(result.ttf)
    (job / "preview.png").write_bytes(preview)
    (job / "meta.json").write_text(json.dumps({"family": family}))
    return {
        "job_id": job_id,
        "family": family,
        "glyph_count": result.glyph_count,
        "missing": result.missing,
        "font_url": f"/api/jobs/{job_id}/font.ttf",
        "preview_url": f"/api/jobs/{job_id}/preview.png",
    }


def _job_file(job_id: str, name: str) -> Path:
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(404, "Not found")
    p = JOBS_DIR / job_id / name
    if not p.is_file():
        raise HTTPException(404, "That result has expired. Please upload again.")
    return p


@app.get("/api/jobs/{job_id}/font.ttf")
def job_font(job_id: str):
    p = _job_file(job_id, "font.ttf")
    family = json.loads(_job_file(job_id, "meta.json").read_text())["family"]
    filename = family.replace(" ", "") + ".ttf"
    return FileResponse(p, media_type="font/ttf", filename=filename)


@app.get("/api/jobs/{job_id}/preview.png")
def job_preview(job_id: str):
    return FileResponse(_job_file(job_id, "preview.png"), media_type="image/png")


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
