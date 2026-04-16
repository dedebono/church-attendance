"""
detection.py — InsightFace detection + embedding pipeline.

Design principles
─────────────────
• Single model singleton — InsightFace is NOT thread-safe for concurrent calls;
  all callers must serialise via the pipeline executor.
• GPU-only embedding (ctx_id = RTX 3060 device 0).
• L2-normalised 512-d embeddings for cheap cosine similarity (dot product).
• Face quality gate: minimum size + score filter before returning.
• GPU warmup on load_model() to eliminate the first-call latency spike.
• All public functions return typed dataclasses — no raw dicts.
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from app.config import settings

# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FaceLandmarks:
    """5-point facial landmarks (kps) from InsightFace."""
    left_eye:   tuple[float, float]
    right_eye:  tuple[float, float]
    nose:       tuple[float, float]
    left_mouth: tuple[float, float]
    right_mouth: tuple[float, float]


@dataclass
class DetectedFace:
    """
    Result of detecting + embedding a single face.

    Fields
    ──────
    bbox        (x1, y1, x2, y2) – ints in original frame pixel coords
    score       Detection confidence [0, 1]
    embedding   512-d L2-normalised ndarray, or None if recognition model absent
    landmarks   5-point kps, or None
    face_area   Bounding box area in pixels (used for size filtering)
    pose        (yaw, pitch, roll) degrees, or None
    """
    bbox:       tuple[int, int, int, int]
    score:      float
    embedding:  Optional[np.ndarray] = None
    landmarks:  Optional[FaceLandmarks] = None
    face_area:  int = 0
    pose:       Optional[tuple[float, float, float]] = None   # yaw, pitch, roll


# ─────────────────────────────────────────────────────────────────────────────
# Model singleton
# ─────────────────────────────────────────────────────────────────────────────

_model_lock = threading.Lock()
_app_instance = None   # insightface.app.FaceAnalysis
_load_time_ms: float = 0.0


def load_model() -> None:
    """
    Initialise InsightFace and run a GPU warmup pass.

    ctx_id=0   → first GPU (RTX 3060)
    ctx_id=-1  → CPU only

    Downloads 'buffalo_l' (~700 MB) to models/ on first run.
    Subsequent runs use the cached ONNX files.
    """
    global _app_instance, _load_time_ms

    with _model_lock:
        if _app_instance is not None:
            logger.warning("InsightFace model already loaded — skipping.")
            return

        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError(
                "InsightFace is not installed. "
                "Run: pip install insightface onnxruntime-gpu"
            ) from exc

        model_root = str(Path(__file__).resolve().parent.parent / "models")
        logger.info(
            f"Loading InsightFace '{settings.insightface_model_name}' "
            f"ctx_id={settings.insightface_ctx_id} root={model_root}"
        )

        t0 = time.perf_counter()
        instance = FaceAnalysis(
            name=settings.insightface_model_name,
            root=model_root,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        instance.prepare(
            ctx_id=settings.insightface_ctx_id,
            det_size=tuple(settings.detection_size),   # e.g. (640, 640)
        )

        # ── GPU Warmup ────────────────────────────────────────────────────
        # Run one forward pass on a black frame so CUDA kernels are compiled
        # before the first real frame arrives.  Without this the first call
        # can take 3-5 s on some systems.
        logger.info("Running GPU warmup inference …")
        dummy = np.zeros((settings.detection_size[1], settings.detection_size[0], 3), dtype=np.uint8)
        try:
            instance.get(dummy)
        except Exception:
            pass   # Warmup errors are non-fatal

        _load_time_ms = (time.perf_counter() - t0) * 1000
        _app_instance = instance
        logger.info(f"InsightFace loaded in {_load_time_ms:.0f} ms.")


def get_model():
    """Return the loaded model or raise if not initialised."""
    if _app_instance is None:
        raise RuntimeError(
            "InsightFace model not loaded. Call detection.load_model() first."
        )
    return _app_instance


def is_model_loaded() -> bool:
    return _app_instance is not None


# ─────────────────────────────────────────────────────────────────────────────
# Detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_faces(
    frame: np.ndarray,
    min_face_size: int = settings.min_face_size_px,
) -> list[DetectedFace]:
    """
    Run InsightFace detection + recognition on a single BGR frame.

    Parameters
    ──────────
    frame          BGR ndarray from OpenCV
    min_face_size  Minimum face bounding-box side length in pixels.
                   Faces smaller than this are discarded.

    Returns
    ───────
    List of DetectedFace objects, sorted by score descending.
    Empty list on error or no detections above threshold.
    """
    model = get_model()

    try:
        raw_faces = model.get(frame)
    except Exception as exc:
        logger.error(f"[detection] InsightFace inference error: {exc}")
        return []

    results: list[DetectedFace] = []

    for face in raw_faces:
        # ── Confidence gate ──────────────────────────────────────────────
        score = float(face.det_score)
        if score < settings.det_score_thresh:
            continue

        # ── Bounding box ─────────────────────────────────────────────────
        x1, y1, x2, y2 = (int(v) for v in face.bbox)
        # Clamp to frame boundaries
        h_f, w_f = frame.shape[:2]
        x1 = max(0, min(x1, w_f - 1))
        y1 = max(0, min(y1, h_f - 1))
        x2 = max(0, min(x2, w_f))
        y2 = max(0, min(y2, h_f))

        face_w = x2 - x1
        face_h = y2 - y1
        face_area = face_w * face_h

        # ── Minimum size gate ─────────────────────────────────────────────
        if face_w < min_face_size or face_h < min_face_size:
            logger.debug(
                f"[detection] Skipping small face {face_w}×{face_h} "
                f"(min={min_face_size}px)"
            )
            continue

        # ── Embedding ─────────────────────────────────────────────────────
        emb: Optional[np.ndarray] = None
        if hasattr(face, "embedding") and face.embedding is not None:
            emb = _normalise(np.array(face.embedding, dtype=np.float32))

        # ── Landmarks ─────────────────────────────────────────────────────
        lmk: Optional[FaceLandmarks] = None
        if hasattr(face, "kps") and face.kps is not None and len(face.kps) == 5:
            kps = face.kps
            lmk = FaceLandmarks(
                left_eye   = (float(kps[0][0]), float(kps[0][1])),
                right_eye  = (float(kps[1][0]), float(kps[1][1])),
                nose       = (float(kps[2][0]), float(kps[2][1])),
                left_mouth = (float(kps[3][0]), float(kps[3][1])),
                right_mouth= (float(kps[4][0]), float(kps[4][1])),
            )

        # ── Pose ──────────────────────────────────────────────────────────
        pose: Optional[tuple[float, float, float]] = None
        if hasattr(face, "pose") and face.pose is not None:
            p = face.pose
            pose = (float(p[0]), float(p[1]), float(p[2]))  # yaw, pitch, roll

        results.append(
            DetectedFace(
                bbox=(x1, y1, x2, y2),
                score=score,
                embedding=emb,
                landmarks=lmk,
                face_area=face_area,
                pose=pose,
            )
        )

    # Sort strongest detections first
    results.sort(key=lambda f: f.score, reverse=True)
    return results


def detect_faces_only(
    frame: np.ndarray,
    min_face_size: int = settings.min_face_size_px,
) -> list[DetectedFace]:
    """
    Detection-only pass — no embedding generated.
    Useful for the tracking stage when embedding is deferred.
    Internally calls detect_faces() since InsightFace bundles both stages.
    """
    return detect_faces(frame, min_face_size=min_face_size)


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _normalise(v: np.ndarray) -> np.ndarray:
    """L2-normalise a vector in-place-ish.  Returns original if norm is 0."""
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v


def resize_frame(
    frame: np.ndarray,
    target_width: int = settings.frame_width,
) -> np.ndarray:
    """
    Resize a frame to target_width preserving aspect ratio.
    Returns the original frame if already at or below target width.
    Uses INTER_LINEAR for speed; switch to INTER_AREA for stronger anti-aliasing.
    """
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame
    scale = target_width / w
    return cv2.resize(
        frame,
        (target_width, int(h * scale)),
        interpolation=cv2.INTER_LINEAR,
    )


def crop_face(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    pad: int = 10,
) -> np.ndarray:
    """
    Crop and return a face region with optional symmetric padding.
    All coordinates are clamped to the frame boundary.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    return frame[y1:y2, x1:x2].copy()


def draw_detections(
    frame: np.ndarray,
    faces: list[DetectedFace],
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw bounding boxes and scores onto a copy of frame.
    Useful for debugging / MJPEG preview streams.
    """
    out = frame.copy()
    for face in faces:
        x1, y1, x2, y2 = face.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{face.score:.2f}"
        cv2.putText(
            out, label, (x1, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
        )
        if face.landmarks:
            for pt in [
                face.landmarks.left_eye,
                face.landmarks.right_eye,
                face.landmarks.nose,
                face.landmarks.left_mouth,
                face.landmarks.right_mouth,
            ]:
                cv2.circle(out, (int(pt[0]), int(pt[1])), 2, (0, 0, 255), -1)
    return out
