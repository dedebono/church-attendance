"""
main.py — FastAPI application entry point.

Startup sequence
----------------
1. Configure logging (loguru)
2. Connect to MongoDB
3. Warm attendance cooldown cache
4. Load InsightFace model
5. Load embedding index from DB
6. Start video capture thread
7. Start processing pipeline task

Shutdown sequence
-----------------
1. Stop pipeline
2. Stop video capture
3. Disconnect MongoDB
"""

from __future__ import annotations

import sys
import asyncio
import base64
import dataclasses
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pydantic import BaseModel, Field

from app.config import settings
from app import database as db
from app.detection import load_model, detect_faces, resize_frame
from app.recognition import embedding_index, MatchConfidence
from app.attendance import (
    try_log_attendance,
    warm_cooldown_cache,
    clear_cooldown,
    get_cooldown_status,
    cooldown_cache,
    webhook_dispatcher,
)
from app.video_capture import VideoCapture, camera_manager
from app import pipeline

# Build the singleton with settings-driven constructor args
video_capture = VideoCapture(
    source=settings.camera_source,
    skip_n=settings.process_every_n_frames,
    target_width=settings.frame_width,
    max_fps=settings.max_capture_fps if settings.max_capture_fps > 0 else None,
)


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logger.remove()
logger.add(
    sys.stdout,
    level=settings.log_level,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
           "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>",
    colorize=True,
)
logger.add(
    settings.log_file,
    level=settings.log_level,
    rotation=settings.log_rotation,
    retention=settings.log_retention,
    enqueue=True,       # Thread-safe async logging
)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- Startup ----
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")

    await db.connect_db()
    await warm_cooldown_cache()
    await webhook_dispatcher.start()

    load_model()

    await embedding_index.load()
    logger.info(f"Embedding index ready: {embedding_index.size} embeddings.")

    video_capture.start()
    # Block up to 5 s for the very first frame so we know the camera is OK
    first = video_capture.wait_for_frame(timeout=5.0)
    if first is None:
        logger.warning(
            "No frame received from camera within 5 s. "
            "Pipeline will start anyway — check CAMERA_SOURCE."
        )
    pipeline.start_pipeline()

    yield   # Application is running

    # ---- Shutdown ----
    pipeline.stop_pipeline()
    video_capture.stop()
    await webhook_dispatcher.stop()
    await db.disconnect_db()
    logger.info("Shutdown complete.")


# ---------------------------------------------------------------------------
# App instance
# ---------------------------------------------------------------------------
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Passive face recognition attendance system. "
        "Detects, tracks, and recognises faces from CCTV/webcam streams "
        "and automatically logs attendance."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(settings.BASE_DIR / "static")), name="static")


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class RecognizeRequest(BaseModel):
    """Base64-encoded JPEG/PNG frame from the client."""
    frame_b64: str = Field(..., description="Base64-encoded image bytes.")
    camera_id: str = Field(default=settings.camera_id)
    top_k: int = Field(default=1, ge=1, le=10, description="Number of top candidates to return.")


class AttendanceRequest(BaseModel):
    member_id: str
    camera_id: str = settings.camera_id


class RegisterUnknownRequest(BaseModel):
    unknown_id: str = Field(..., description="MongoDB _id of the unknown_faces document.")
    member_id:  str
    name:       str
    metadata:   dict[str, Any] = {}


class CreateMemberRequest(BaseModel):
    member_id: str
    name:      str
    metadata:  dict[str, Any] = {}


class UpdateMemberRequest(BaseModel):
    name:     Optional[str] = None
    metadata: Optional[dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
async def health():
    stats = video_capture.get_stats()
    db_alive = await db.ping_db()
    idx = embedding_index.get_stats()
    return {
        "status": "ok" if db_alive else "degraded",
        "version": settings.app_version,
        "pipeline_running": pipeline._is_running,
        "database": {"connected": db_alive},
        "recognition": {
            "embeddings": idx.total_embeddings,
            "members":    idx.total_members,
            "high_threshold": idx.high_threshold,
            "low_threshold":  idx.low_threshold,
        },
        "camera": {
            "source":         stats.source,
            "is_running":     stats.is_running,
            "grabbed_total":  stats.grabbed_total,
            "decoded_total":  stats.decoded_total,
            "dropped_total":  stats.dropped_total,
            "actual_fps":     stats.actual_fps,
            "reconnect_count":stats.reconnect_count,
        },
    }


# ---------------------------------------------------------------------------
# POST /recognize
# ---------------------------------------------------------------------------

@app.post("/recognize", tags=["Recognition"])
async def recognize(request: RecognizeRequest):
    """
    Accept a single base64-encoded frame and return all detected faces
    with recognition results.  Supports top-k candidates per face.
    """
    try:
        img_bytes = base64.b64decode(request.frame_b64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Failed to decode image.")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}")

    frame = resize_frame(frame, settings.frame_width)

    loop = asyncio.get_event_loop()
    detected = await loop.run_in_executor(None, detect_faces, frame)

    results = []
    for face in detected:
        if face.embedding is None:
            continue

        if request.top_k == 1:
            match = embedding_index.match(face.embedding)
            candidates = [{
                "member_id":  match.member_id,
                "similarity": match.similarity,
                "confidence": match.confidence.name,
            }]
        else:
            top = embedding_index.match_top_k(face.embedding, k=request.top_k)
            candidates = [{
                "member_id":  m.member_id,
                "similarity": m.similarity,
                "confidence": m.confidence.name,
            } for m in top]

        best = embedding_index.match(face.embedding)
        entry: dict[str, Any] = {
            "bbox":       list(face.bbox),
            "score":      round(face.score, 3),
            "member_id":  best.member_id,
            "similarity": best.similarity,
            "confidence": best.confidence.name,
            "is_known":   best.is_known,
            "candidates": candidates,
        }
        if best.is_known and best.member_id:
            member = await db.get_member(best.member_id)
            entry["name"] = member.get("name") if member else best.member_id
            await try_log_attendance(
                best.member_id,
                request.camera_id,
                similarity=best.similarity,
            )
        results.append(entry)

    return {"faces": results, "count": len(results)}


# ---------------------------------------------------------------------------
# POST /attendance  (manual log)
# ---------------------------------------------------------------------------

@app.post("/attendance", tags=["Attendance"])
async def log_attendance_manual(request: AttendanceRequest):
    """
    Manually log attendance for a known member (admin use).
    Bypasses the passive pipeline cooldown via a forced camera_id.
    """
    member = await db.get_member(request.member_id)
    if member is None:
        raise HTTPException(status_code=404, detail="Member not found.")

    event = await try_log_attendance(request.member_id, request.camera_id)
    if event is None:
        status = get_cooldown_status(request.member_id, request.camera_id)
        return {
            "status":    "skipped",
            "reason":    "cooldown_active",
            "cooldown":  status,
        }
    return {"status": "logged", "event": event.to_dict()}


# ---------------------------------------------------------------------------
# GET /attendance  (query logs)
# ---------------------------------------------------------------------------

@app.get("/attendance", tags=["Attendance"])
async def get_attendance_logs(
    member_id: Optional[str] = None,
    camera_id: Optional[str] = None,
    since:     Optional[datetime] = None,
    until:     Optional[datetime] = None,
    skip:      int = 0,
    limit:     int = 100,
):
    """Query attendance logs with optional filters and pagination."""
    logs = await db.get_attendance_logs(
        member_id=member_id,
        camera_id=camera_id,
        since=since,
        until=until,
        skip=skip,
        limit=limit,
    )
    total = await db.count_attendance(member_id=member_id, since=since)
    return {"logs": logs, "count": len(logs), "total": total}


# ---------------------------------------------------------------------------
# GET /attendance/cooldown/{member_id}
# ---------------------------------------------------------------------------

@app.get("/attendance/cooldown/{member_id}", tags=["Attendance"])
async def get_member_cooldown(
    member_id: str,
    camera_id: str = settings.camera_id,
):
    """
    Return the cooldown status for a specific member + camera pair.
    Useful for admin dashboards and debugging the pipeline.
    """
    if not await db.get_member(member_id):
        raise HTTPException(status_code=404, detail="Member not found.")
    return get_cooldown_status(member_id, camera_id)


# ---------------------------------------------------------------------------
# DELETE /attendance/cooldown/{member_id}  (admin override)
# ---------------------------------------------------------------------------

@app.delete("/attendance/cooldown/{member_id}", tags=["Attendance"])
async def reset_member_cooldown(
    member_id: str,
    camera_id: Optional[str] = None,
):
    """
    Clear a member's cooldown so their next appearance is logged immediately.

    camera_id  None → clear for ALL cameras.
               str  → clear for a specific camera only.
    """
    if not await db.get_member(member_id):
        raise HTTPException(status_code=404, detail="Member not found.")
    cleared = await clear_cooldown(member_id, camera_id)
    return {
        "status":   "cleared",
        "member_id": member_id,
        "camera_id": camera_id,
        "entries_cleared": cleared,
    }


# ---------------------------------------------------------------------------
# GET /attendance/cooldown  (full cache snapshot)
# ---------------------------------------------------------------------------

@app.get("/attendance/cooldown", tags=["Attendance"])
async def get_all_cooldowns():
    """
    Return a full snapshot of the in-memory cooldown cache.
    Keys are 'member_id::camera_id' (or just member_id if per_camera=false).
    """
    return {
        "per_camera": settings.attendance_cooldown_per_camera,
        "cooldown_window_s": settings.attendance_cooldown_seconds,
        "active_entries": cooldown_cache.size(),
        "snapshot": cooldown_cache.snapshot(),
    }


# ---------------------------------------------------------------------------
# GET /attendance/webhook/stats
# ---------------------------------------------------------------------------

@app.get("/attendance/webhook/stats", tags=["Attendance"])
async def get_webhook_stats():
    """
    Return delivery statistics and circuit-breaker state for the
    external attendance webhook.
    """
    return webhook_dispatcher.stats()


# ---------------------------------------------------------------------------
# GET /unknown-faces
# ---------------------------------------------------------------------------

@app.get("/unknown-faces", tags=["Unknown Faces"])
async def get_unknown_faces(
    limit:     int = 50,
    skip:      int = 0,
    processed: Optional[bool] = False,
):
    """List unknown face records with pagination."""
    faces = await db.get_unknown_faces(limit=limit, skip=skip, processed=processed)
    total = await db.count_unknown_faces(processed=processed)
    return {"unknown_faces": faces, "count": len(faces), "total": total}


# ---------------------------------------------------------------------------
# POST /register-unknown
# ---------------------------------------------------------------------------

@app.post("/register-unknown", tags=["Unknown Faces"])
async def register_unknown(request: RegisterUnknownRequest):
    """
    Promote an unknown face to a registered member.

    Steps:
    1. Fetch unknown face document (includes embedding).
    2. Upsert member record (create or update).
    3. Store embedding in MongoDB under the member.
    4. Append embedding to the in-memory index.
    5. Mark unknown face as processed.
    """
    unknown = await db.get_unknown_face_by_id(request.unknown_id)
    if not unknown:
        raise HTTPException(status_code=404, detail="Unknown face not found.")
    if unknown.get("processed"):
        raise HTTPException(status_code=409, detail="This unknown face has already been processed.")

    # Check embedding capacity per member
    emb_count = await db.count_embeddings_for_member(request.member_id)
    if emb_count >= settings.max_embeddings_per_member:
        raise HTTPException(
            status_code=422,
            detail=f"Member already has {emb_count} embeddings (max={settings.max_embeddings_per_member}). "
                   "Delete an existing embedding first.",
        )

    # Upsert member (creates if new, updates name/metadata if existing)
    is_new = await db.upsert_member(
        member_id=request.member_id,
        name=request.name,
        metadata=request.metadata,
    )

    embedding_vec: list[float] = unknown["embedding"]
    await db.insert_embedding(
        request.member_id,
        embedding_vec,
        source="registration",
    )

    await embedding_index.add_embedding(
        request.member_id,
        np.array(embedding_vec, dtype=np.float32),
    )

    await db.mark_unknown_processed(
        request.unknown_id,
        registered_as=request.member_id,
    )

    logger.info(
        f"Unknown {request.unknown_id} → member '{request.member_id}' "
        f"({'new' if is_new else 'existing'})."
    )
    return {
        "status":    "registered",
        "is_new":    is_new,
        "member_id": request.member_id,
        "name":      request.name,
        "embeddings_stored": emb_count + 1,
    }


# ---------------------------------------------------------------------------
# POST /members  (create from scratch — no unknown face)
# ---------------------------------------------------------------------------

@app.post("/members", tags=["Members"])
async def create_member(request: CreateMemberRequest):
    """Create a new member record without an initial embedding."""
    try:
        await db.insert_member({
            "member_id": request.member_id,
            "name":      request.name,
            "metadata":  request.metadata,
            "created_at": datetime.now(timezone.utc),
        })
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"status": "created", "member_id": request.member_id}


@app.get("/members", tags=["Members"])
async def list_members(
    skip:   int = 0,
    limit:  int = 100,
    search: Optional[str] = None,
):
    """Return paginated member list, optionally filtered by name."""
    members = await db.get_all_members(skip=skip, limit=limit, search=search)
    total   = await db.count_members()
    return {"members": members, "count": len(members), "total": total}


@app.get("/members/{member_id}", tags=["Members"])
async def get_member(member_id: str):
    member = await db.get_member(member_id)
    if member is None:
        raise HTTPException(status_code=404, detail="Member not found.")
    return member


@app.patch("/members/{member_id}", tags=["Members"])
async def update_member(member_id: str, request: UpdateMemberRequest):
    """Partial update of member name or metadata."""
    if request.metadata is not None:
        await db.update_member_metadata(member_id, request.metadata)
    if request.name is not None:
        await db.upsert_member(member_id, request.name, request.metadata or {})
    member = await db.get_member(member_id)
    if member is None:
        raise HTTPException(status_code=404, detail="Member not found.")
    return member


@app.delete("/members/{member_id}", tags=["Members"])
async def delete_member(member_id: str):
    """Delete a member, all their embeddings, and remove them from the live index."""
    deleted = await db.delete_member(member_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Member not found.")
    removed = await embedding_index.remove_member(member_id)
    return {"status": "deleted", "member_id": member_id, "embeddings_removed": removed}


@app.get("/members/{member_id}/embeddings", tags=["Members"])
async def get_member_embeddings(member_id: str):
    """List metadata for a member's stored embeddings (vectors not included)."""
    if not await db.get_member(member_id):
        raise HTTPException(status_code=404, detail="Member not found.")
    embs = await db.get_embeddings_for_member(member_id)
    return {"member_id": member_id, "embeddings": embs, "count": len(embs)}


@app.delete("/members/{member_id}/embeddings/{embedding_id}", tags=["Members"])
async def delete_embedding(member_id: str, embedding_id: str):
    """Delete a specific embedding. Triggers a full index reload."""
    deleted = await db.delete_embedding(embedding_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Embedding not found.")
    # Reload to keep in-memory index consistent
    await embedding_index.load()
    return {"status": "deleted", "embedding_id": embedding_id}


# ---------------------------------------------------------------------------
# GET /pipeline/status
# ---------------------------------------------------------------------------

@app.get("/pipeline/status", tags=["System"])
async def pipeline_status():
    """Return the current pipeline results snapshot and frame counters."""
    stats = video_capture.get_stats()
    return {
        "running":        pipeline._is_running,
        "last_results":   pipeline.get_last_results(),
        "camera_grabbed": stats.grabbed_total,
        "camera_decoded": stats.decoded_total,
        "actual_fps":     stats.actual_fps,
    }


@app.get("/camera/stats", tags=["System"])
async def camera_stats():
    """Detailed capture metrics for the current camera stream."""
    return dataclasses.asdict(video_capture.get_stats())


@app.get("/recognition/stats", tags=["Recognition"])
async def recognition_stats():
    """Current state of the in-memory embedding index."""
    return dataclasses.asdict(embedding_index.get_stats())


@app.post("/recognition/reload", tags=["Recognition"])
async def reload_recognition_index():
    """
    Force a full reload of the embedding index from MongoDB.
    Use after bulk-importing embeddings or correcting data.
    """
    await embedding_index.load()
    idx = embedding_index.get_stats()
    return {
        "status":     "reloaded",
        "embeddings": idx.total_embeddings,
        "members":    idx.total_members,
        "load_ms":    idx.last_load_ms,
    }


@app.post("/unknown-faces/purge", tags=["Unknown Faces"])
async def purge_unknown_faces():
    """Delete oldest unknown faces beyond the configured storage limit."""
    deleted = await db.purge_old_unknown_faces()
    return {"status": "purged", "deleted": deleted}
