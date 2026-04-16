"""
tracking.py — Face tracking via ByteTrack with a Kalman-filter IoU fallback.

Architecture
────────────
                  ┌─────────────────────────────┐
                  │  DetectedFace list (from      │
                  │  InsightFace this frame)      │
                  └──────────────┬──────────────┘
                                 │  [x1,y1,x2,y2,score]
                  ┌──────────────▼──────────────┐
                  │      ByteTrack / KalmanIoU   │
                  │  ┌──────────────────────┐    │
                  │  │  High-score dets     │    │
                  │  │  → Hungarian match   │    │
                  │  │    vs. active tracks │    │
                  │  └──────────────────────┘    │
                  │  ┌──────────────────────┐    │
                  │  │  Low-score dets      │    │
                  │  │  → second-round match│    │
                  │  │    vs. lost tracks   │    │
                  │  └──────────────────────┘    │
                  └──────────────┬──────────────┘
                                 │  TrackResult list
                  ┌──────────────▼──────────────┐
                  │  Pipeline embedding trigger  │
                  │  • is_new → embed + match    │
                  │  • recognised → attendance   │
                  └─────────────────────────────┘

Track States (KalmanIoUTracker)
───────────────────────────────
  TENTATIVE  →  newly born, needs `min_hits` confirmations
  CONFIRMED  →  actively tracked, ID exposed to pipeline
  LOST       →  no match for `max_age` frames, then DELETED

ByteTrack vs KalmanIoUTracker
──────────────────────────────
• ByteTrack (pip install bytetracker) — production-quality,
  uses Kalman filter + two-stage matching with score splitting.
• KalmanIoUTracker — pure-Python fallback with a simple
  constant-velocity Kalman filter + IoU Hungarian matching.
  No extra dependencies; good enough for < 20 faces per frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np
from loguru import logger

from app.config import settings


# ─────────────────────────────────────────────────────────────────────────────
# Public data types
# ─────────────────────────────────────────────────────────────────────────────

class TrackState(Enum):
    TENTATIVE = auto()
    CONFIRMED  = auto()
    LOST       = auto()


@dataclass
class TrackResult:
    """
    Represents one tracked face in the current frame.

    Attributes
    ──────────
    track_id        Persistent integer ID throughout the track's lifetime.
    bbox            (x1, y1, x2, y2) in frame pixel coordinates.
    score           Detection confidence that produced this track update.
    state           Current track state (TENTATIVE | CONFIRMED | LOST).
    is_new          True on the very first frame this track is CONFIRMED.
    age             Frame count since this track was created.
    hits            Total frames this track was matched to a detection.
    frames_since_update  Frames elapsed since last detection match (0 = this frame).
    """
    track_id:            int
    bbox:                tuple[int, int, int, int]
    score:               float
    state:               TrackState = TrackState.CONFIRMED
    is_new:              bool = False
    age:                 int = 1
    hits:                int = 1
    frames_since_update: int = 0


# ─────────────────────────────────────────────────────────────────────────────
# Linear assignment (scipy or lap)
# ─────────────────────────────────────────────────────────────────────────────

def _linear_assignment(cost: np.ndarray) -> tuple[list[int], list[int]]:
    """
    Solve the linear-sum-assignment problem.
    Tries `lap` (faster) first, falls back to `scipy`.
    Returns (row_indices, col_indices).
    """
    if cost.size == 0:
        return [], []
    try:
        import lap                       # pip install lap
        _, row_idx, col_idx = lap.lapjv(cost, extend_cost=True)
        valid = row_idx >= 0
        return list(np.where(valid)[0]), list(row_idx[valid])
    except ImportError:
        from scipy.optimize import linear_sum_assignment
        row_idx, col_idx = linear_sum_assignment(cost)
        return list(row_idx), list(col_idx)


# ─────────────────────────────────────────────────────────────────────────────
# IoU helpers
# ─────────────────────────────────────────────────────────────────────────────

def _iou_batch(
    bboxes_a: np.ndarray,   # (N, 4)  x1y1x2y2
    bboxes_b: np.ndarray,   # (M, 4)
) -> np.ndarray:
    """
    Vectorised IoU matrix of shape (N, M).
    bboxes_a rows correspond to tracks; bboxes_b rows to detections.
    """
    if len(bboxes_a) == 0 or len(bboxes_b) == 0:
        return np.zeros((len(bboxes_a), len(bboxes_b)), dtype=np.float32)

    area_a = (bboxes_a[:, 2] - bboxes_a[:, 0]) * (bboxes_a[:, 3] - bboxes_a[:, 1])  # (N,)
    area_b = (bboxes_b[:, 2] - bboxes_b[:, 0]) * (bboxes_b[:, 3] - bboxes_b[:, 1])  # (M,)

    # Broadcast to (N, M)
    ix1 = np.maximum(bboxes_a[:, 0:1], bboxes_b[:, 0])    # (N, M)
    iy1 = np.maximum(bboxes_a[:, 1:2], bboxes_b[:, 1])
    ix2 = np.minimum(bboxes_a[:, 2:3], bboxes_b[:, 2])
    iy2 = np.minimum(bboxes_a[:, 3:3+1], bboxes_b[:, 3])

    inter_w = np.maximum(0, ix2 - ix1)
    inter_h = np.maximum(0, iy2 - iy1)
    inter   = inter_w * inter_h                             # (N, M)
    union   = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Simple Kalman filter (constant velocity model)
# ─────────────────────────────────────────────────────────────────────────────

class _KalmanBBox:
    """
    4-state Kalman filter for a single bounding box (cx, cy, s, r) where:
      cx, cy = centre
      s      = area               (state for scale)
      r      = aspect ratio w/h   (assumed constant)

    Measurement vector: (cx, cy, s, r)
    State vector:       (cx, cy, s, r, vx, vy, vs)   7-d
    """

    ndim = 4  # measurement dims
    dt   = 1  # time step = 1 frame

    def __init__(self) -> None:
        # State transition matrix F (7×7)
        self.F = np.eye(7, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 3] = self.dt   # position += velocity

        # Measurement matrix H (4×7)
        self.H = np.eye(4, 7, dtype=np.float32)

        # Measurement noise R (4×4)
        self.R = np.eye(4, dtype=np.float32)
        self.R[2:, 2:] *= 10.0

        # Process noise Q (7×7)
        self.Q = np.eye(7, dtype=np.float32)
        self.Q[4:, 4:] *= 0.01

        # Covariance matrix P (7×7) – initialised large to accept first measurement
        self.P = np.eye(7, dtype=np.float32)
        self.P[4:, 4:] *= 1000.0
        self.P *= 10.0

        self.x: np.ndarray = np.zeros((7, 1), dtype=np.float32)  # state vector

    @staticmethod
    def _xyxy_to_xysra(bbox: tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        w = float(x2 - x1)
        h = float(y2 - y1)
        cx = x1 + w / 2
        cy = y1 + h / 2
        s  = w * h
        r  = w / (h + 1e-5)
        return np.array([[cx], [cy], [s], [r]], dtype=np.float32)

    @staticmethod
    def _xysra_to_xyxy(z: np.ndarray) -> tuple[int, int, int, int]:
        cx, cy, s, r = float(z[0]), float(z[1]), float(z[2]), float(z[3])
        s = max(s, 1.0)
        w = math.sqrt(s * r)
        h = s / (w + 1e-5)
        return (
            int(cx - w / 2),
            int(cy - h / 2),
            int(cx + w / 2),
            int(cy + h / 2),
        )

    def initiate(self, bbox: tuple[int, int, int, int]) -> None:
        z = self._xyxy_to_xysra(bbox)
        self.x[:4] = z
        self.x[4:] = 0.0

    def predict(self) -> tuple[int, int, int, int]:
        """Advance state one step and return the predicted bbox."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self._xysra_to_xyxy(self.x[:4])

    def update(self, bbox: tuple[int, int, int, int]) -> None:
        """Correct the state with a new measurement."""
        z = self._xyxy_to_xysra(bbox)
        S = self.H @ self.P @ self.H.T + self.R       # Innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)      # Kalman gain
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(7) - K @ self.H) @ self.P

    @property
    def state_bbox(self) -> tuple[int, int, int, int]:
        return self._xysra_to_xyxy(self.x[:4])


# ─────────────────────────────────────────────────────────────────────────────
# Track object
# ─────────────────────────────────────────────────────────────────────────────

class _Track:
    """Internal track with Kalman state and lifecycle counters."""

    _id_counter: int = 0

    @classmethod
    def _next_id(cls) -> int:
        cls._id_counter += 1
        return cls._id_counter

    def __init__(self, bbox: tuple[int, int, int, int], score: float) -> None:
        self.track_id: int = self._next_id()
        self.score:    float = score
        self.state:    TrackState = TrackState.TENTATIVE
        self.age:      int = 1       # frames since creation
        self.hits:     int = 1       # total detection matches
        self.frames_since_update: int = 0
        self._prev_state_was_tentative = True   # for is_new detection

        self._kf = _KalmanBBox()
        self._kf.initiate(bbox)

    # ── State transitions ─────────────────────────────────────────────────

    def predict(self) -> tuple[int, int, int, int]:
        self.age += 1
        self.frames_since_update += 1
        return self._kf.predict()

    def update(self, bbox: tuple[int, int, int, int], score: float) -> None:
        self.score = score
        self.hits += 1
        self.frames_since_update = 0
        self._kf.update(bbox)

    def mark_missed(self) -> None:
        if self.state == TrackState.TENTATIVE:
            self.state = TrackState.LOST   # Tentative tracks die immediately on miss

    def confirm(self) -> None:
        self.state = TrackState.CONFIRMED

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self._kf.state_bbox

    @property
    def is_deleted(self) -> bool:
        return self.state == TrackState.LOST and self.frames_since_update > 0

    def to_result(self, is_new: bool = False) -> TrackResult:
        return TrackResult(
            track_id=self.track_id,
            bbox=self.bbox,
            score=round(self.score, 4),
            state=self.state,
            is_new=is_new,
            age=self.age,
            hits=self.hits,
            frames_since_update=self.frames_since_update,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Kalman + IoU + Hungarian tracker  (production fallback, no extra deps)
# ─────────────────────────────────────────────────────────────────────────────

class KalmanIoUTracker:
    """
    Single-class multi-object tracker using:
      1. Kalman filtering (constant velocity) for motion prediction
      2. Vectorised IoU cost matrix
      3. Hungarian (linear sum) assignment
      4. Two-pass matching (high-conf → low-conf, like ByteTrack)
      5. TENTATIVE → CONFIRMED → LOST lifecycle with configurable thresholds

    Parameters
    ──────────
    max_age    Frames a track survives without a detection match.
    min_hits   Detections needed to confirm a tentative track.
    iou_thresh Minimum IoU cost threshold for a valid match.
    """

    def __init__(
        self,
        max_age:    int   = settings.bytetrack_buffer,
        min_hits:   int   = 3,
        iou_thresh: float = 1.0 - settings.bytetrack_match_thresh,   # cost ≤ this
    ) -> None:
        self.max_age    = max_age
        self.min_hits   = min_hits
        self.iou_thresh = iou_thresh
        self._tracks:   list[_Track] = []
        self._frame_id: int = 0
        self._confirmed_ids: set[int] = set()   # IDs ever confirmed, for is_new

    def update(
        self,
        detections: list[tuple[tuple[int, int, int, int], float]],
    ) -> list[TrackResult]:
        """
        Feed current frame detections and return all CONFIRMED active tracks.

        Parameters
        ──────────
        detections  List of (bbox, score) tuples from detect_faces().

        Returns
        ───────
        List of TrackResult for all CONFIRMED tracks visible this frame.
        Includes tracks matched this frame AND recently-lost confirmed tracks
        (with frames_since_update > 0) up to max_age frames.
        """
        self._frame_id += 1

        # ── Predict all tracks forward one step ───────────────────────────
        for t in self._tracks:
            t.predict()

        # ── Split detections into high/low confidence ─────────────────────
        high_dets = [(b, s) for b, s in detections if s >= settings.bytetrack_track_thresh]
        low_dets  = [(b, s) for b, s in detections if s <  settings.bytetrack_track_thresh]

        # ── First-pass: match high-score dets to all tracks ───────────────
        active_tracks = [t for t in self._tracks if t.frames_since_update <= self.max_age]
        matches_h, unmatched_tracks_h, unmatched_dets_h = self._match(
            active_tracks, high_dets, thresh=self.iou_thresh
        )
        for ti, di in matches_h:
            active_tracks[ti].update(*high_dets[di])
            if (active_tracks[ti].hits >= self.min_hits
                    and active_tracks[ti].state == TrackState.TENTATIVE):
                active_tracks[ti].confirm()

        # ── Second-pass: match low-score dets to remaining tracks ─────────
        remaining_tracks = [active_tracks[i] for i in unmatched_tracks_h]
        matches_l, unmatched_tracks_l, _ = self._match(
            remaining_tracks, low_dets, thresh=self.iou_thresh
        )
        for ti, di in matches_l:
            remaining_tracks[ti].update(*low_dets[di])

        # ── Mark unmatched tracks ─────────────────────────────────────────
        for i in unmatched_tracks_l:
            remaining_tracks[i].mark_missed()
        still_unmatched = {active_tracks[i].track_id for i in unmatched_tracks_h
                           if active_tracks[i] not in remaining_tracks}
        for t in active_tracks:
            if t.track_id in still_unmatched:
                t.mark_missed()

        # ── Spawn new TENTATIVE tracks from unmatched high-conf dets ─────
        for di in unmatched_dets_h:
            new_trk = _Track(*high_dets[di])
            # Immediately confirm single-detection-high-conf faces
            if high_dets[di][1] >= settings.bytetrack_high_thresh and self.min_hits == 1:
                new_trk.confirm()
            self._tracks.append(new_trk)

        # ── Cull lost tracks ──────────────────────────────────────────────
        self._tracks = [
            t for t in self._tracks
            if not (t.state == TrackState.LOST
                    and t.frames_since_update > self.max_age)
        ]

        # ── Build results for CONFIRMED active tracks ─────────────────────
        results: list[TrackResult] = []
        for t in self._tracks:
            if t.state != TrackState.CONFIRMED:
                continue
            is_new = t.track_id not in self._confirmed_ids
            if is_new:
                self._confirmed_ids.add(t.track_id)
            results.append(t.to_result(is_new=is_new))

        return results

    def reset(self) -> None:
        """Clear all tracks (e.g., on camera switch)."""
        self._tracks.clear()
        self._confirmed_ids.clear()
        _Track._id_counter = 0
        logger.info("KalmanIoUTracker reset.")

    @staticmethod
    def _match(
        tracks: list[_Track],
        dets:   list[tuple[tuple[int, int, int, int], float]],
        thresh: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """
        Build IoU cost matrix and solve with Hungarian algorithm.
        Returns (matches, unmatched_track_indices, unmatched_det_indices).
        """
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))

        trk_bboxes = np.array([t.bbox for t in tracks], dtype=np.float32)
        det_bboxes = np.array([d[0] for d in dets], dtype=np.float32)

        iou = _iou_batch(trk_bboxes, det_bboxes)   # (N_tracks, N_dets)
        cost = 1.0 - iou                            # minimise cost → maximise IoU

        row_idx, col_idx = _linear_assignment(cost)

        matches:          list[tuple[int, int]] = []
        unmatched_tracks: list[int] = list(range(len(tracks)))
        unmatched_dets:   list[int] = list(range(len(dets)))

        for ri, ci in zip(row_idx, col_idx):
            if cost[ri, ci] > thresh:
                continue   # IoU too low — not a valid match
            matches.append((ri, ci))
            if ri in unmatched_tracks:
                unmatched_tracks.remove(ri)
            if ci in unmatched_dets:
                unmatched_dets.remove(ci)

        return matches, unmatched_tracks, unmatched_dets


# ─────────────────────────────────────────────────────────────────────────────
# ByteTrack wrapper
# ─────────────────────────────────────────────────────────────────────────────

class _ByteTrackWrapper:
    """
    Wraps the `bytetracker` pip package, which is the Python port of
    the official ByteTrack C++ implementation.

    Input format expected by BYTETracker.update():
      np.ndarray of shape (N, 6) — [x1, y1, x2, y2, score, class_id]
    """

    def __init__(self) -> None:
        from bytetracker import BYTETracker

        class _Args:
            track_thresh = settings.bytetrack_track_thresh
            track_buffer = settings.bytetrack_buffer
            match_thresh = settings.bytetrack_match_thresh
            mot20        = False

        self._bt = BYTETracker(args=_Args(), frame_rate=settings.bytetrack_frame_rate)
        self._confirmed_ids: set[int] = set()
        logger.info(
            f"BYTETracker initialised "
            f"track_thresh={settings.bytetrack_track_thresh} "
            f"match_thresh={settings.bytetrack_match_thresh} "
            f"buffer={settings.bytetrack_buffer}"
        )

    def update(
        self,
        detections: list[tuple[tuple[int, int, int, int], float]],
        frame_shape: tuple[int, int],
    ) -> list[TrackResult]:
        if not detections:
            return []

        # Build [x1, y1, x2, y2, score, class_id=0] array
        arr = np.array(
            [[*bbox, score, 0.0] for bbox, score in detections],
            dtype=np.float32,
        )

        try:
            online = self._bt.update(arr, frame_shape, frame_shape)
        except Exception as exc:
            logger.error(f"[ByteTrack] update error: {exc}")
            return []

        results: list[TrackResult] = []
        for t in online:
            tid = int(t.track_id)
            x1 = int(t.tlwh[0])
            y1 = int(t.tlwh[1])
            x2 = int(t.tlwh[0] + t.tlwh[2])
            y2 = int(t.tlwh[1] + t.tlwh[3])

            is_new = tid not in self._confirmed_ids
            self._confirmed_ids.add(tid)

            results.append(
                TrackResult(
                    track_id=tid,
                    bbox=(x1, y1, x2, y2),
                    score=float(t.score),
                    state=TrackState.CONFIRMED,
                    is_new=is_new,
                )
            )
        return results

    def reset(self) -> None:
        self._confirmed_ids.clear()


# ─────────────────────────────────────────────────────────────────────────────
# Public FaceTracker — auto-selects backend
# ─────────────────────────────────────────────────────────────────────────────

class FaceTracker:
    """
    Public tracker interface.  Auto-selects ByteTrack if available,
    otherwise falls back to KalmanIoUTracker.

    One instance per camera (allows independent track-ID namespaces).

    Usage
    ─────
    tracker = FaceTracker()
    tracker.initialise()                   # call once at startup
    tracks = tracker.update(detections, frame_shape)
    """

    def __init__(self) -> None:
        self._backend: Optional[_ByteTrackWrapper | KalmanIoUTracker] = None
        self._backend_name: str = "none"
        self._frame_id: int = 0

    def initialise(self) -> None:
        """Load the best available tracker backend."""
        if self._backend is not None:
            return   # Already initialised

        try:
            self._backend = _ByteTrackWrapper()
            self._backend_name = "ByteTrack"
        except ImportError:
            logger.warning(
                "bytetracker not found — using KalmanIoUTracker fallback. "
                "For best tracking: pip install bytetracker lap"
            )
            self._backend = KalmanIoUTracker(
                max_age=settings.bytetrack_buffer,
                min_hits=settings.bytetrack_min_hits,
                iou_thresh=1.0 - settings.bytetrack_match_thresh,
            )
            self._backend_name = "KalmanIoUTracker"

        logger.info(f"FaceTracker backend: {self._backend_name}")

    def update(
        self,
        detections: list[tuple[tuple[int, int, int, int], float]],
        frame_shape: tuple[int, int],
    ) -> list[TrackResult]:
        """
        Update tracker with detections from the current frame.

        Parameters
        ──────────
        detections  List of (bbox, score) where bbox = (x1, y1, x2, y2).
        frame_shape (height, width) of the frame — required by ByteTrack.

        Returns
        ───────
        List[TrackResult] for all active CONFIRMED tracks this frame.
        """
        self._frame_id += 1

        if self._backend is None:
            raise RuntimeError(
                "FaceTracker has not been initialised. Call .initialise() first."
            )

        if isinstance(self._backend, _ByteTrackWrapper):
            return self._backend.update(detections, frame_shape)
        else:
            return self._backend.update(detections)

    def reset(self) -> None:
        """Reset tracker state (e.g., on camera reconnect)."""
        if self._backend is not None:
            self._backend.reset()
        self._frame_id = 0
        logger.info(f"FaceTracker ({self._backend_name}) reset.")

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def frame_id(self) -> int:
        return self._frame_id


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def iou_scalar(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> float:
    """Compute IoU between two (x1,y1,x2,y2) bounding boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / union if union > 0 else 0.0


def get_best_embedding_for_track(
    track_bbox:  tuple[int, int, int, int],
    bbox_emb_map: dict[tuple, np.ndarray],
    min_iou: float = 0.30,
) -> Optional[np.ndarray]:
    """
    Find the embedding whose detection bbox best overlaps the track bbox.
    Returns None if no detection exceeds min_iou.

    This is needed because ByteTrack / KalmanIoU may return a Kalman-predicted
    bbox that doesn't exactly match any detection bbox from this frame.
    """
    best_iou = min_iou
    best_emb: Optional[np.ndarray] = None
    for det_bbox, emb in bbox_emb_map.items():
        v = iou_scalar(track_bbox, det_bbox)
        if v > best_iou:
            best_iou = v
            best_emb = emb
    return best_emb


def draw_tracks(
    frame: np.ndarray,
    tracks: list[TrackResult],
    color_known:   tuple[int, int, int] = (0, 200, 0),
    color_unknown: tuple[int, int, int] = (0, 100, 255),
    color_new:     tuple[int, int, int] = (255, 215, 0),
) -> np.ndarray:
    """
    Overlay track bounding boxes and IDs on a copy of frame.
    Useful for debug/MJPEG preview streams.

      green  = confirmed + recognised
      orange = new track
      blue   = confirmed + unknown
    """
    out = frame.copy()
    for t in tracks:
        color = color_new if t.is_new else color_known
        x1, y1, x2, y2 = t.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        label = f"ID:{t.track_id}"
        if t.is_new:
            label += " NEW"
        label += f" s:{t.score:.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(
            out, label,
            (x1, y1 - 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
        )
    return out


# Lazy import guard for draw_tracks
try:
    import cv2
except ImportError:
    def draw_tracks(frame, tracks, **kw):  # type: ignore
        return frame
