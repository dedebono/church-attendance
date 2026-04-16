"""
pipeline.py — Central async processing loop.

Stage map
─────────
  VideoCapture  →  [every N frames]  →  detect_faces (GPU, executor)
                                      →  FaceTracker.update (CPU, executor)
                                      →  per-track: embedding trigger
                                      →  EmbeddingIndex.match
                                      →  try_log_attendance / save_unknown

Embedding trigger optimisation
───────────────────────────────
GPU embedding is skipped for a track_id once it has been successfully
recognised.  Subsequent frames for the same track only call
try_log_attendance (pure in-memory, zero GPU cost).

Thread model
────────────
• _run_loop is an asyncio Task — non-blocking I/O (DB, webhook) runs inline.
• detect_faces and _tracker.update are sync/blocking — both are dispatched to
  a ThreadPoolExecutor so the event loop never stalls.
• The executor has max_workers=1 to enforce serial GPU access (InsightFace
  is not thread-safe for concurrent CUDA calls).
"""

from __future__ import annotations

import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from app.config import settings
from app.detection import (
    DetectedFace,
    detect_faces,
    crop_face,
    draw_detections,
)
from app.tracking import (
    FaceTracker,
    TrackResult,
    TrackState,
    get_best_embedding_for_track,
    draw_tracks,
)
from app.recognition import embedding_index, MatchResult
from app.attendance import try_log_attendance
from app import database as db


# ─────────────────────────────────────────────────────────────────────────────
# Thread pool — single worker enforces serial GPU access
# ─────────────────────────────────────────────────────────────────────────────
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline-gpu")


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline state
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FaceResult:
    """Serialisable result for one tracked face in a single frame."""
    track_id:    int
    bbox:        tuple[int, int, int, int]
    score:       float
    member_id:   Optional[str]
    name:        Optional[str]
    similarity:  float
    status:      str    # "known" | "unknown" | "no_embedding"
    is_new:      bool
    track_age:   int
    track_hits:  int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d


# Global state (module level for simplicity; could be a class)
_is_running:          bool = False
_tracker:             FaceTracker = FaceTracker()
_last_results:        list[FaceResult] = []
_recognised_tracks:   dict[int, str] = {}    # track_id → member_id  (session cache)
_unknown_debounce:    dict[int, float] = {}  # track_id → last unknown-save monotonic time
_UNKNOWN_DEBOUNCE_S:  float = 30.0           # seconds between re-saves of the same track


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def start_pipeline() -> None:
    """Initialise tracker and launch the async processing loop."""
    global _is_running
    if _is_running:
        logger.warning("Pipeline already running.")
        return
    _tracker.initialise()
    _is_running = True
    asyncio.create_task(_run_loop(), name="pipeline_loop")
    logger.info(f"Pipeline started (tracker: {_tracker.backend_name}).")


def stop_pipeline() -> None:
    """Request the pipeline loop to exit cleanly."""
    global _is_running
    _is_running = False
    logger.info("Pipeline stop requested.")


def get_last_results() -> list[dict]:
    """Thread-safe snapshot of the most recent frame's results."""
    return [r.to_dict() for r in _last_results]


def reset_track(track_id: int) -> None:
    """Remove a track from the session recognition cache (admin use)."""
    _recognised_tracks.pop(track_id, None)
    _unknown_debounce.pop(track_id, None)


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────

async def _run_loop() -> None:
    global _last_results, _recognised_tracks, _unknown_debounce

    from app.video_capture import video_capture
    loop = asyncio.get_event_loop()

    logger.info("Pipeline loop started.")

    while _is_running:
        # Yield to keep the event loop responsive (~100-poll ceiling)
        await asyncio.sleep(0.01)

        frame = video_capture.read_latest_frame()
        if frame is None:
            continue

        # ── Stage 1: Detection (GPU → executor) ──────────────────────────
        try:
            detected: list[DetectedFace] = await loop.run_in_executor(
                _executor, detect_faces, frame
            )
        except Exception as exc:
            logger.error(f"[pipeline] Detection error: {exc}")
            continue

        if not detected:
            _last_results = []
            continue

        logger.debug(f"[pipeline] {len(detected)} face(s) detected.")

        # ── Stage 2: Tracking (CPU → executor) ───────────────────────────
        det_input = [(d.bbox, d.score) for d in detected]
        h, w = frame.shape[:2]

        try:
            tracks: list[TrackResult] = await loop.run_in_executor(
                _executor,
                _tracker.update,
                det_input,
                (h, w),
            )
        except Exception as exc:
            logger.error(f"[pipeline] Tracking error: {exc}")
            continue

        if not tracks:
            _last_results = []
            continue

        logger.debug(
            f"[pipeline] {len(tracks)} active track(s) "
            f"(frame #{_tracker.frame_id})"
        )

        # ── Stage 3: Build detection bbox → embedding lookup ─────────────
        # InsightFace returns embeddings aligned with detections.
        # Tracks have Kalman-predicted bboxes → use IoU to associate them.
        bbox_emb_map: dict[tuple, np.ndarray] = {
            d.bbox: d.embedding
            for d in detected
            if d.embedding is not None
        }

        # ── Stage 4: Per-track processing ─────────────────────────────────
        frame_results: list[FaceResult] = []
        tasks = []

        for track in tracks:
            task = asyncio.create_task(
                _process_track(track, frame, bbox_emb_map)
            )
            tasks.append(task)

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                logger.error(f"[pipeline] Track processing error: {r}")
            elif r is not None:
                frame_results.append(r)

        _last_results = frame_results

        # ── Prune stale session caches ────────────────────────────────────
        active_ids = {t.track_id for t in tracks}
        _recognised_tracks = {
            tid: mid for tid, mid in _recognised_tracks.items()
            if tid in active_ids
        }
        _unknown_debounce = {
            tid: ts for tid, ts in _unknown_debounce.items()
            if tid in active_ids
        }

    logger.info("Pipeline loop exited.")


# ─────────────────────────────────────────────────────────────────────────────
# Per-track processing
# ─────────────────────────────────────────────────────────────────────────────

async def _process_track(
    track:        TrackResult,
    frame:        np.ndarray,
    bbox_emb_map: dict[tuple, np.ndarray],
) -> FaceResult:
    """
    Process a single tracked face and return a FaceResult.

    Embedding trigger rule:
      • NEW track or UNRECOGNISED track  → get embedding + match
      • Already recognised track         → skip GPU, just log attendance
    """
    global _recognised_tracks, _unknown_debounce

    tid = track.track_id

    base = FaceResult(
        track_id=tid,
        bbox=track.bbox,
        score=track.score,
        member_id=None,
        name=None,
        similarity=0.0,
        status="unknown",
        is_new=track.is_new,
        track_age=track.age,
        track_hits=track.hits,
    )

    # ── Already recognised: fast path ────────────────────────────────────
    if tid in _recognised_tracks:
        mid = _recognised_tracks[tid]
        base.member_id = mid
        base.status    = "known"
        await try_log_attendance(
            mid,
            similarity=0.0,   # similarity not re-computed on fast path
            track_id=tid,
        )
        return base

    # ── Get embedding from this frame's detection results ─────────────────
    embedding = get_best_embedding_for_track(track.bbox, bbox_emb_map)

    if embedding is None:
        base.status = "no_embedding"
        return base

    # ── Embedding match (vectorised dot product — very fast) ──────────────
    match: MatchResult = embedding_index.match(embedding)
    base.similarity = round(match.similarity, 4)

    if match.is_known and match.member_id:
        # ── Known face ────────────────────────────────────────────────────
        member = await db.get_member(match.member_id)
        base.member_id = match.member_id
        base.name      = member.get("name") if member else match.member_id
        base.status    = "known"

        _recognised_tracks[tid] = match.member_id
        await try_log_attendance(
            match.member_id,
            similarity=match.similarity,
            track_id=tid,
        )

    else:
        # ── Unknown face ──────────────────────────────────────────────────
        base.status = "unknown"

        # Debounce: don't save the same unknown track every frame
        import time
        now = time.monotonic()
        last_save = _unknown_debounce.get(tid, 0.0)
        if now - last_save >= _UNKNOWN_DEBOUNCE_S:
            _unknown_debounce[tid] = now
            asyncio.create_task(
                _save_unknown_face(frame, track.bbox, embedding.tolist())
            )

    return base


# ─────────────────────────────────────────────────────────────────────────────
# Unknown face persistence
# ─────────────────────────────────────────────────────────────────────────────

async def _save_unknown_face(
    frame:     np.ndarray,
    bbox:      tuple[int, int, int, int],
    embedding: list[float],
) -> None:
    """Crop face, write JPEG, insert DB record. Fire-and-forget."""
    try:
        face_img = crop_face(frame, bbox, pad=10)
        if face_img.size == 0:
            return   # Degenerate crop (edge of frame)

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:8]
        filename = f"{ts}_{uid}.{settings.unknown_image_format}"
        img_path = Path(settings.unknown_image_dir) / filename

        # cv2.imwrite is blocking — fine for file I/O on a local SSD
        ok = cv2.imwrite(str(img_path), face_img)
        if not ok:
            logger.warning(f"[pipeline] Failed to write unknown face image: {img_path}")
            return

        await db.insert_unknown_face(str(img_path), embedding)
        logger.debug(f"[pipeline] Unknown face saved: {filename}")
    except Exception as exc:
        logger.error(f"[pipeline] save_unknown_face error: {exc}")
