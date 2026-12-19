"""Scan to DWG: a small local web app.  Upload a PDF, process it, export DWG.

Run:  python -m uvicorn app:app --port 8000   (from this folder), then open http://127.0.0.1:8000
Everything stays on this computer.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from engine import convert_pdf

HERE = Path(__file__).resolve().parent
FRONT = HERE.parent / "frontend"
WORK = Path(tempfile.gettempdir()) / "scan-to-dwg"
WORK.mkdir(parents=True, exist_ok=True)
MAX_MB = 200

app = FastAPI(title="Scan to DWG")
jobs: dict[str, dict] = {}
_lock = threading.Lock()


def _run(job_id: str, pdf: Path, out: Path):
    job = jobs[job_id]

    def progress(i, n, what):
        job["message"] = f"Page {i + 1} of {n}" + ("" if what == "page" else f": {what}")
        job["progress"] = round(100 * i / max(1, n))

    try:
        info = convert_pdf(str(pdf), str(out), progress)
        job.update(state="done", progress=100, pages=info["pages"], objects=info["entities"],
                   kinds=info["kinds"], seconds=info["seconds"],
                   message=f"Ready: {info['pages']} page(s), {info['entities']:,} objects")
    except Exception as e:  # report, keep the server running
        traceback.print_exc()
        job.update(state="error", message=f"Could not process this PDF: {e}")


@app.post("/api/process")
async def process(file: UploadFile = File(...)):
    name = file.filename or "drawing.pdf"
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Please choose a PDF file.")
    job_id = uuid.uuid4().hex[:12]
    folder = WORK / job_id
    folder.mkdir(parents=True)
    pdf = folder / "input.pdf"
    size = 0
    with open(pdf, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_MB << 20:
                shutil.rmtree(folder, ignore_errors=True)
                raise HTTPException(413, f"The file is larger than {MAX_MB} MB.")
            f.write(chunk)
    with open(pdf, "rb") as f:
        if f.read(5) != b"%PDF-":
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(400, "This file is not a PDF.")
    stem = Path(name).stem
    jobs[job_id] = {"state": "working", "progress": 0, "message": "Starting", "name": stem}
    threading.Thread(target=_run, args=(job_id, pdf, folder / "result.dxf"), daemon=True).start()
    return {"job": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job.")
    return JSONResponse(job)


@app.get("/api/jobs/{job_id}/drawing.dxf")
def job_result(job_id: str):
    job = jobs.get(job_id)
    if not job or job.get("state") != "done":
        raise HTTPException(404, "Not ready.")
    return FileResponse(WORK / job_id / "result.dxf", media_type="application/dxf",
                        filename=f"{job['name']}.dxf")


app.mount("/", StaticFiles(directory=str(FRONT), html=True), name="front")
