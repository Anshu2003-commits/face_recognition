"""FastAPI application: REST API + static dashboard."""
from __future__ import annotations

import csv
import io
import logging
import sqlite3
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import BASE_DIR, Settings, settings as default_settings
from .database import Database
from .face_engine import FaceEngine, decode_image
from .models import ensure_models
from .service import EnrollmentError, FaceService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp", "application/octet-stream"}


def build_engine(s: Settings) -> FaceEngine:
    ensure_models(s.models_dir)
    return FaceEngine(s.detector_model, s.recognizer_model, score_threshold=s.detection_score,
                      nms_threshold=s.nms_threshold, max_side=s.max_image_side,
                      min_face_size=s.min_face_size)


def create_app(settings: Settings = default_settings, engine: FaceEngine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(settings.db_path)
        app.state.service = FaceService(settings, engine or build_engine(settings), db)
        yield
        db.close()

    app = FastAPI(title="FaceTrack API", version="1.0.0", lifespan=lifespan,
                  description="Face recognition attendance system - YuNet + SFace on OpenCV DNN.")

    def svc() -> FaceService:
        return app.state.service

    async def read_image(upload: UploadFile):
        if upload.content_type and upload.content_type not in ALLOWED_TYPES:
            raise HTTPException(415, f"Unsupported file type: {upload.content_type}")
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Image larger than 8 MB")
        return decode_image(data)

    # ------------------------------------------------------------------ meta
    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/ui/")

    @app.get("/api/health")
    def health():
        s = svc()
        return {"status": "ok", "people": s.db.count_persons(), "embeddings": len(s.index),
                "match_threshold": s.settings.match_threshold}

    @app.get("/api/stats")
    def stats():
        s = svc()
        today = s.db.attendance_for(date.today())
        total = s.db.count_persons()
        return {"total_people": total, "present_today": len(today),
                "attendance_rate": round(len(today) / total, 3) if total else 0.0,
                "last_7_days": s.db.daily_counts(7)}

    # ------------------------------------------------------------------ people
    @app.get("/api/persons")
    def list_persons():
        return svc().db.list_persons()

    @app.post("/api/persons", status_code=201)
    async def register(name: str = Form(..., min_length=1, max_length=100),
                       employee_id: str = Form(..., min_length=1, max_length=50),
                       department: str = Form("", max_length=100),
                       files: list[UploadFile] = File(...)):
        if len(files) > 20:
            raise HTTPException(400, "At most 20 photos per request")
        images = [(f.filename or f"photo{i + 1}", await read_image(f)) for i, f in enumerate(files)]
        try:
            pid, result = svc().register(name, employee_id, department, images)
        except sqlite3.IntegrityError:
            raise HTTPException(409, f"Employee ID '{employee_id}' already exists")
        except EnrollmentError as e:
            raise HTTPException(422, str(e))
        return {"person": svc().db.get_person(pid), "accepted": result.accepted, "rejected": result.rejected}

    @app.post("/api/persons/{person_id}/photos")
    async def add_photos(person_id: int, files: list[UploadFile] = File(...)):
        if not svc().db.get_person(person_id):
            raise HTTPException(404, "Person not found")
        images = [(f.filename or f"photo{i + 1}", await read_image(f)) for i, f in enumerate(files[:20])]
        result = svc().enroll(person_id, images)
        return {"person": svc().db.get_person(person_id), "accepted": result.accepted,
                "rejected": result.rejected}

    @app.delete("/api/persons/{person_id}", status_code=204)
    def delete_person(person_id: int):
        if not svc().delete(person_id):
            raise HTTPException(404, "Person not found")

    @app.get("/api/persons/{person_id}/avatar")
    def avatar(person_id: int):
        path = svc().settings.faces_dir / f"{person_id}.jpg"
        if not path.exists():
            raise HTTPException(404, "No avatar")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    # ------------------------------------------------------------------ recognition
    @app.post("/api/recognize")
    async def recognize(file: UploadFile = File(...), mark_attendance: bool = Query(False)):
        img = await read_image(file)
        if img is None:
            raise HTTPException(400, "Could not decode image")
        return svc().recognize(img, mark_attendance=mark_attendance)

    # ------------------------------------------------------------------ attendance
    @app.get("/api/attendance")
    def attendance(day: date | None = None):
        return svc().db.attendance_for(day or date.today())

    @app.get("/api/attendance/export")
    def export(day: date | None = None):
        day = day or date.today()
        rows = svc().db.attendance_for(day)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["Name", "Employee ID", "Department", "Date", "First seen", "Last seen", "Confidence"])
        for r in rows:
            w.writerow([r["name"], r["employee_id"], r["department"], r["day"],
                        r["first_seen"][11:], r["last_seen"][11:], f"{r['confidence']:.3f}"])
        return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={
            "Content-Disposition": f'attachment; filename="attendance_{day.isoformat()}.csv"'})

    app.mount("/ui", StaticFiles(directory=BASE_DIR / "static", html=True), name="ui")
    return app


app = create_app()
