"""
config.py — Centralized configuration for the Face Recognition Attendance System.
All values can be overridden via environment variables or a .env file.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent          # face-service/
STATIC_UNKNOWN_DIR = BASE_DIR / "static" / "unknown"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Ensure critical directories exist at import time
for _dir in (STATIC_UNKNOWN_DIR, MODELS_DIR, LOGS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Settings model
# ---------------------------------------------------------------------------
class Settings(BaseSettings):
    """
    All configuration values.  Pydantic-settings reads from:
      1. Environment variables  (highest priority)
      2. .env file in the project root
      3. Defaults defined here
    """

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------
    # Application
    # ------------------------------------------------------------------
    app_name: str = "Face Recognition Attendance System"
    app_version: str = "1.0.0"
    debug: bool = False

    # ------------------------------------------------------------------
    # Server
    # ------------------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1          # Keep 1 for GPU — multiple workers would
                              # load InsightFace models multiple times.

    # ------------------------------------------------------------------
    # MongoDB
    # ------------------------------------------------------------------
    mongo_uri: str = "mongodb://mongodb:27017"
    mongo_db: str = "face_attendance"

    # Collection names
    col_members:    str = "members"
    col_embeddings: str = "embeddings"
    col_attendance: str = "attendance_logs"
    col_unknown:    str = "unknown_faces"
    # MongoDB connection pool
    mongo_max_pool_size: int = 10
    mongo_connect_timeout_ms: int = 5_000
    mongo_socket_timeout_ms:  int = 10_000

    # ------------------------------------------------------------------
    # Video / Camera
    # ------------------------------------------------------------------
    # Accepts: integer index (webcam) or RTSP URL string
    camera_source: str = "0"
    frame_width: int = 640           # Resize target width (maintains aspect ratio)
    process_every_n_frames: int = 5  # Decode 1 out of every N grabbed frames
    camera_id: str = "CAM-01"        # Logical camera identifier stored in logs
    # Optional decode-rate cap (fps). 0 = uncapped.
    # Useful when the camera runs at 30 fps but the pipeline only needs 10 fps.
    max_capture_fps: float = 0.0

    # ------------------------------------------------------------------
    # InsightFace / Detection
    # ------------------------------------------------------------------
    insightface_model_name: str = "buffalo_l"   # Detection + recognition bundle
    insightface_ctx_id: int = 0                 # GPU device index (0 = first GPU)
    detection_size: tuple[int, int] = (640, 640)
    det_score_thresh: float = 0.5               # Minimum detection confidence
    min_face_size_px: int = 40                  # Discard faces smaller than this (px)

    # ------------------------------------------------------------------
    # Face Recognition / Matching
    # ------------------------------------------------------------------
    similarity_threshold:      float = 0.60   # Low threshold  (UNCERTAIN match)
    recognition_high_threshold: float = 0.70  # High threshold (CERTAIN match)
    embedding_dim:              int   = 512

    # ------------------------------------------------------------------
    # Attendance Cooldown
    # ------------------------------------------------------------------
    attendance_cooldown_seconds: int = 600         # 10 minutes per (member, camera) pair
    attendance_cooldown_per_camera: bool = True    # True  → cooldown key = (member_id, camera_id)
                                                   # False → cooldown key = member_id only

    # ------------------------------------------------------------------
    # Unknown Face Storage
    # ------------------------------------------------------------------
    unknown_image_dir:    str = str(STATIC_UNKNOWN_DIR)
    unknown_image_format: str = "jpg"             # jpg | png
    max_unknown_face_store:    int = 5000          # Prune oldest when exceeded
    max_embeddings_per_member: int = 5             # Max face embeddings per member

    # ------------------------------------------------------------------
    # External Attendance Webhook
    # ------------------------------------------------------------------
    external_api_enabled: bool = False
    external_api_url:     str  = ""
    external_api_timeout_seconds:  float = 5.0
    external_api_secret:           str   = ""   # Sent as Bearer token in Authorization header
    # Retry policy
    webhook_max_retries:           int   = 3     # Attempts per event (1 = no retry)
    webhook_retry_delay_seconds:   float = 1.0   # Base delay; doubles each attempt
    # Circuit breaker — pause delivery after too many consecutive failures
    webhook_circuit_open_threshold: int  = 5     # Open after this many failures
    webhook_circuit_reset_seconds:  int  = 120   # Seconds before auto-reset

    # ------------------------------------------------------------------
    # ByteTrack
    # ------------------------------------------------------------------
    bytetrack_track_thresh: float = 0.5    # Score ≥ this → high-confidence det
    bytetrack_high_thresh: float = 0.6     # Score ≥ this → immediately confirm on first hit
    bytetrack_match_thresh: float = 0.8    # IoU ≥ this for a valid match
    bytetrack_frame_rate: int = 30
    bytetrack_buffer: int = 30             # Frames to keep lost tracks alive
    bytetrack_min_hits: int = 3            # Detections needed to confirm a tentative track

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    log_level: str = "INFO"
    log_file: str = str(LOGS_DIR / "app.log")
    log_rotation: str = "10 MB"
    log_retention: str = "7 days"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings singleton."""
    return Settings()


# Convenience alias — import this everywhere
settings = get_settings()
