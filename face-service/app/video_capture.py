"""
video_capture.py — Production-grade multi-threaded RTSP / webcam frame reader.

Architecture
============

                ┌──────────────────────────────────────────────────────────┐
                │ Capture Thread (_grab_loop)                               │
                │  • Calls cap.grab() as fast as the camera allows          │
                │  • Counts every grabbed frame                             │
                │  • Signals _decode_event when a new grab is ready         │
                └───────────────────┬──────────────────────────────────────┘
                                    │ _decode_event.set()
                ┌───────────────────▼──────────────────────────────────────┐
                │ Decode Thread (_decode_loop)                              │
                │  • Calls cap.retrieve() only every N grabs               │  ← Frame Skipping
                │  • Resizes frame to target_width                          │
                │  • Puts result into FrameBuffer (bounded queue)           │
                └───────────────────┬──────────────────────────────────────┘
                                    │ queue.put_nowait()
                ┌───────────────────▼──────────────────────────────────────┐
                │ FrameBuffer (collections.deque, maxlen=1)                 │
                │  • Always holds the latest decoded+resized frame          │
                │  • read_latest_frame() is lock-protected O(1) peek        │
                └──────────────────────────────────────────────────────────┘

Why split grab and decode into two threads?
  - cap.grab() drains the camera's network / kernel buffer; if we don't call
    it fast enough the buffer fills and we get stale frames or disconnects.
  - cap.retrieve() decodes JPEG → BGR which takes CPU time.  Keeping them
    separate means the camera stream stays fresh even while we are decoding.

Frame Skipping Strategy
  The decode thread maintains a grab counter and only calls retrieve() on
  every Nth grab.  Skipped grabs are discarded after grab() so the OS-level
  ring buffer stays drained.  This is more correct than the naive approach
  of calling read() (= grab+retrieve) and sleeping, which causes buffering.

FPS Throttle (optional)
  For webcams that run at 30+ fps but where the pipeline only needs 10 fps,
  the FPS limiter in the decode thread adds a sleep so that we don't waste
  CPU decoding frames that will never be processed.

Thread Safety
  All shared state is protected by threading.Lock or threading.Event.
  The public API (start/stop/read_latest_frame) is safe to call from any
  thread or coroutine.
"""

from __future__ import annotations

import threading
import time
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional, Union

import cv2
import numpy as np
from loguru import logger

from app.config import settings


# ─────────────────────────────────────────────────────────────────────────────
# Stats snapshot
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CaptureStats:
    """Immutable snapshot of stream health metrics."""
    grabbed_total: int = 0          # Total raw grabs from camera
    decoded_total: int = 0          # Frames actually decoded (= grabbed / skip_n)
    dropped_total: int = 0          # Grab failures (network issues, etc.)
    reconnect_count: int = 0        # How many times the stream was reopened
    queue_full_drops: int = 0       # Decoded frames discarded (consumer too slow)
    actual_fps: float = 0.0         # Observed decode fps over last window
    source: str = ""
    is_running: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Frame buffer  —  always-fresh, lock-protected single-slot deque
# ─────────────────────────────────────────────────────────────────────────────

class _FrameBuffer:
    """Thread-safe single-slot frame store backed by a maxlen=1 deque."""

    def __init__(self) -> None:
        self._buf: Deque[np.ndarray] = deque(maxlen=1)
        self._lock = threading.Lock()
        self._ready = threading.Event()     # Set when ≥ 1 frame is available

    def put(self, frame: np.ndarray) -> None:
        with self._lock:
            self._buf.append(frame)
        self._ready.set()

    def get(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        """Block until a frame is available (or timeout) and return a copy."""
        if not self._ready.wait(timeout=timeout):
            return None
        with self._lock:
            if not self._buf:
                return None
            return self._buf[-1].copy()

    def peek(self) -> Optional[np.ndarray]:
        """Non-blocking read — returns copy of latest or None."""
        with self._lock:
            return self._buf[-1].copy() if self._buf else None

    @property
    def has_frame(self) -> bool:
        return self._ready.is_set()


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class VideoCapture:
    """
    Multi-threaded, auto-reconnecting video frame reader with:

    • Dedicated grab thread  → keeps the camera buffer drained at full speed
    • Dedicated decode thread → decodes + resizes every N-th frame
    • Adaptive frame skipping  (skip_n set via config or dynamically)
    • FPS throttle (optional) to limit decode rate for slow consumers
    • Exponential back-off reconnect (2 s → 4 s → 8 s … up to 30 s)
    • Rich stats (actual fps, drop counts, reconnect count)
    • Context-manager support (``with VideoCapture() as cap:``)

    Parameters
    ----------
    source : str | int | None
        Camera source.  ``None`` reads from ``settings.camera_source``.
        Integers select a local webcam; strings are RTSP/HTTP URLs.
    skip_n : int | None
        Decode 1 out of every ``skip_n`` grabbed frames.
        ``None`` reads ``settings.process_every_n_frames``.
    target_width : int | None
        Resize decoded frames to this width (preserving aspect ratio).
        ``None`` reads ``settings.frame_width``.
    max_fps : float | None
        Optional upper-bound on decode rate (e.g., 15.0).
        ``None`` means uncapped (limited only by camera + skip_n).
    """

    # Reconnect back-off sequence (seconds)
    _BACKOFF = [2, 4, 8, 15, 30]

    def __init__(
        self,
        source: Union[str, int, None] = None,
        skip_n: Optional[int] = None,
        target_width: Optional[int] = None,
        max_fps: Optional[float] = None,
    ) -> None:
        # ── Source ───────────────────────────────────────────────────────
        raw = source if source is not None else settings.camera_source
        try:
            self._source: Union[str, int] = int(raw)
        except (ValueError, TypeError):
            self._source = str(raw)

        # ── Frame skipping ───────────────────────────────────────────────
        self._skip_n: int = max(
            1,
            skip_n if skip_n is not None else settings.process_every_n_frames,
        )

        # ── Resize target ────────────────────────────────────────────────
        self._target_width: int = (
            target_width if target_width is not None else settings.frame_width
        )

        # ── FPS throttle ─────────────────────────────────────────────────
        self._min_decode_interval: float = (
            1.0 / max_fps if (max_fps and max_fps > 0) else 0.0
        )

        # ── OpenCV handle ────────────────────────────────────────────────
        self._cap_lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None

        # ── Frame buffer ─────────────────────────────────────────────────
        self._buf = _FrameBuffer()

        # ── Synchronisation ───────────────────────────────────────────────
        self._stop_event = threading.Event()
        self._grab_event = threading.Event()   # grab→decode signal

        # ── Threads ───────────────────────────────────────────────────────
        self._grab_thread: Optional[threading.Thread] = None
        self._decode_thread: Optional[threading.Thread] = None

        # ── Statistics ────────────────────────────────────────────────────
        self._grabbed_total: int = 0
        self._decoded_total: int = 0
        self._dropped_total: int = 0
        self._reconnect_count: int = 0
        self._queue_full_drops: int = 0
        self._fps_window: Deque[float] = deque(maxlen=60)  # timestamps of decodes
        self._stats_lock = threading.Lock()

    # ─────────────────────────────────────────────────────────────────────
    # Context manager
    # ─────────────────────────────────────────────────────────────────────

    def __enter__(self) -> "VideoCapture":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()

    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Open the camera and launch both background threads."""
        if not self._stop_event.is_set() and self._grab_thread is not None:
            logger.warning("VideoCapture.start() called while already running.")
            return

        self._stop_event.clear()
        self._open_capture()   # Raises RuntimeError if camera unavailable

        self._grab_thread = threading.Thread(
            target=self._grab_loop,
            name=f"vc-grab:{self._source}",
            daemon=True,
        )
        self._decode_thread = threading.Thread(
            target=self._decode_loop,
            name=f"vc-decode:{self._source}",
            daemon=True,
        )

        self._decode_thread.start()
        self._grab_thread.start()

        logger.info(
            f"VideoCapture started — source={self._source!r}  "
            f"skip_n={self._skip_n}  target_width={self._target_width}  "
            f"max_fps={'uncapped' if self._min_decode_interval == 0 else f'{1/self._min_decode_interval:.1f}'}"
        )

    def stop(self, timeout: float = 4.0) -> None:
        """Signal threads to stop and release all resources."""
        self._stop_event.set()
        self._grab_event.set()  # Unblock decode thread if waiting

        for t in (self._grab_thread, self._decode_thread):
            if t is not None and t.is_alive():
                t.join(timeout=timeout)

        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

        self._grab_thread = None
        self._decode_thread = None
        logger.info(
            f"VideoCapture stopped — grabbed={self._grabbed_total}  "
            f"decoded={self._decoded_total}  dropped={self._dropped_total}  "
            f"reconnects={self._reconnect_count}"
        )

    def read_latest_frame(self) -> Optional[np.ndarray]:
        """
        Non-blocking.  Return the most recently decoded+resized frame,
        or ``None`` if no frame has been captured yet.
        """
        return self._buf.peek()

    def wait_for_frame(self, timeout: float = 5.0) -> Optional[np.ndarray]:
        """
        Block until a frame is available (or timeout expires).
        Useful at startup to confirm the camera is working before proceeding.
        """
        return self._buf.get(timeout=timeout)

    # ─────────────────────────────────────────────────────────────────────
    # Properties
    # ─────────────────────────────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return (
            not self._stop_event.is_set()
            and self._grab_thread is not None
            and self._grab_thread.is_alive()
        )

    @property
    def has_frame(self) -> bool:
        """True as soon as the first frame has been decoded."""
        return self._buf.has_frame

    @property
    def skip_n(self) -> int:
        return self._skip_n

    @skip_n.setter
    def skip_n(self, value: int) -> None:
        """Dynamically change the frame-skip ratio at runtime (thread-safe)."""
        self._skip_n = max(1, int(value))
        logger.info(f"VideoCapture skip_n updated to {self._skip_n}")

    def get_stats(self) -> CaptureStats:
        """Return a snapshot of current stream metrics."""
        with self._stats_lock:
            fps = (
                len(self._fps_window)
                / (self._fps_window[-1] - self._fps_window[0])
                if len(self._fps_window) >= 2
                else 0.0
            )
            return CaptureStats(
                grabbed_total=self._grabbed_total,
                decoded_total=self._decoded_total,
                dropped_total=self._dropped_total,
                reconnect_count=self._reconnect_count,
                queue_full_drops=self._queue_full_drops,
                actual_fps=round(fps, 2),
                source=str(self._source),
                is_running=self.is_running,
            )

    # ─────────────────────────────────────────────────────────────────────
    # Internal — camera open / reconnect
    # ─────────────────────────────────────────────────────────────────────

    def _open_capture(self) -> None:
        """Open (or re-open) the camera. Raises RuntimeError on the initial open."""
        cap = cv2.VideoCapture(self._source)

        # Suppress RTSP buffering — keep only the very latest frame
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Optional: request a specific codec for RTSP (reduces latency)
        if isinstance(self._source, str) and self._source.startswith("rtsp"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"H264"))

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Cannot open video source {self._source!r}. "
                "Check CAMERA_SOURCE in .env and ensure the device/URL is reachable."
            )

        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
            self._cap = cap

        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        logger.debug(
            f"Camera opened: {int(w)}×{int(h)} @ {fps:.1f} fps  source={self._source!r}"
        )

    def _reconnect(self) -> None:
        """
        Attempt to re-open the camera with exponential back-off.
        Blocks until successful or stop is requested.
        """
        for delay in self._BACKOFF:
            if self._stop_event.is_set():
                return
            logger.warning(f"Reconnecting to {self._source!r} in {delay}s …")
            time.sleep(delay)
            try:
                self._open_capture()
                with self._stats_lock:
                    self._reconnect_count += 1
                logger.info(f"Reconnected to {self._source!r} (attempt #{self._reconnect_count})")
                return
            except RuntimeError as exc:
                logger.error(f"Reconnect failed: {exc}")

        # Exhausted back-off sequence — keep retrying at max interval
        while not self._stop_event.is_set():
            time.sleep(self._BACKOFF[-1])
            try:
                self._open_capture()
                with self._stats_lock:
                    self._reconnect_count += 1
                logger.info(f"Reconnected to {self._source!r} (attempt #{self._reconnect_count})")
                return
            except RuntimeError as exc:
                logger.error(f"Reconnect still failing: {exc}")

    # ─────────────────────────────────────────────────────────────────────
    # Internal — grab thread
    # ─────────────────────────────────────────────────────────────────────

    def _grab_loop(self) -> None:
        """
        Continuously call cap.grab() to drain the camera buffer.
        This is intentionally as tight (fast) as possible — no sleep.
        Every grab signals the decode thread via _grab_event.
        """
        logger.debug(f"[grab-thread] started for {self._source!r}")
        consecutive_failures = 0
        max_consecutive_failures = 60   # ~2 sec at 30fps before reconnect

        while not self._stop_event.is_set():
            with self._cap_lock:
                cap = self._cap

            if cap is None or not cap.isOpened():
                logger.warning("[grab-thread] no open capture; waiting for reconnect …")
                time.sleep(0.5)
                continue

            # ------ Critical: grab() does NOT decode, so it is very fast ------
            ok = cap.grab()

            if ok:
                consecutive_failures = 0
                with self._stats_lock:
                    self._grabbed_total += 1
                # Signal decode thread that a fresh grab is ready
                self._grab_event.set()
            else:
                consecutive_failures += 1
                with self._stats_lock:
                    self._dropped_total += 1

                if consecutive_failures % 10 == 0:
                    logger.warning(
                        f"[grab-thread] {consecutive_failures} consecutive grab failures"
                    )

                if consecutive_failures >= max_consecutive_failures:
                    logger.error(
                        f"[grab-thread] {consecutive_failures} consecutive failures — "
                        "initiating reconnect …"
                    )
                    self._reconnect()
                    consecutive_failures = 0

                time.sleep(0.033)   # ~30 fps back-pressure on error

        logger.debug("[grab-thread] exited.")

    # ─────────────────────────────────────────────────────────────────────
    # Internal — decode thread
    # ─────────────────────────────────────────────────────────────────────

    def _decode_loop(self) -> None:
        """
        Wait for grab signals, then call cap.retrieve() every skip_n-th grab.
        Resize and push the result into the frame buffer.
        """
        logger.debug(f"[decode-thread] started for {self._source!r}")
        grab_counter: int = 0
        last_decode_time: float = 0.0

        while not self._stop_event.is_set():
            # Block until the grab thread signals a new frame (or stop)
            signalled = self._grab_event.wait(timeout=1.0)
            if not signalled:
                continue
            self._grab_event.clear()

            grab_counter += 1

            # ── Frame skip: only decode every skip_n-th grab ──────────────
            if grab_counter % self._skip_n != 0:
                continue    # grab() was already called — frame is discarded

            # ── FPS throttle ─────────────────────────────────────────────
            if self._min_decode_interval > 0:
                now = time.monotonic()
                elapsed = now - last_decode_time
                if elapsed < self._min_decode_interval:
                    time.sleep(self._min_decode_interval - elapsed)

            # ── Retrieve (decode) ─────────────────────────────────────────
            with self._cap_lock:
                cap = self._cap

            if cap is None:
                continue

            ret, frame = cap.retrieve()
            if not ret or frame is None:
                logger.debug("[decode-thread] retrieve() returned no frame.")
                continue

            # ── Resize ───────────────────────────────────────────────────
            frame = self._resize(frame)

            # ── Push to buffer ────────────────────────────────────────────
            self._buf.put(frame)

            # ── Update stats ──────────────────────────────────────────────
            now = time.monotonic()
            last_decode_time = now
            with self._stats_lock:
                self._decoded_total += 1
                self._fps_window.append(now)

        logger.debug("[decode-thread] exited.")

    # ─────────────────────────────────────────────────────────────────────
    # Internal — frame resize
    # ─────────────────────────────────────────────────────────────────────

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        """
        Resize frame to self._target_width, preserving aspect ratio.
        Returns the original frame if it is already at or below the target.
        """
        h, w = frame.shape[:2]
        if w <= self._target_width:
            return frame
        scale = self._target_width / w
        new_h = int(h * scale)
        return cv2.resize(
            frame,
            (self._target_width, new_h),
            interpolation=cv2.INTER_LINEAR,   # Fast + good quality for downscale
        )


# ─────────────────────────────────────────────────────────────────────────────
# Multi-camera manager  (future multi-camera support)
# ─────────────────────────────────────────────────────────────────────────────

class CameraManager:
    """
    Manages multiple VideoCapture instances keyed by camera_id.

    Usage
    -----
    manager = CameraManager()
    manager.add("CAM-01", source="rtsp://…")
    manager.add("CAM-02", source=0)
    manager.start_all()

    frame = manager.read("CAM-01")
    stats = manager.stats("CAM-01")

    manager.stop_all()
    """

    def __init__(self) -> None:
        self._cameras: dict[str, VideoCapture] = {}

    def add(
        self,
        camera_id: str,
        source: Union[str, int, None] = None,
        skip_n: Optional[int] = None,
        target_width: Optional[int] = None,
        max_fps: Optional[float] = None,
    ) -> None:
        if camera_id in self._cameras:
            logger.warning(f"CameraManager: camera_id '{camera_id}' already registered. Replacing.")
            self._cameras[camera_id].stop()
        self._cameras[camera_id] = VideoCapture(
            source=source,
            skip_n=skip_n,
            target_width=target_width,
            max_fps=max_fps,
        )
        logger.info(f"CameraManager: registered camera '{camera_id}'.")

    def start_all(self) -> None:
        for cid, cap in self._cameras.items():
            try:
                cap.start()
            except RuntimeError as exc:
                logger.error(f"CameraManager: failed to start '{cid}': {exc}")

    def stop_all(self) -> None:
        for cap in self._cameras.values():
            cap.stop()
        self._cameras.clear()

    def read(self, camera_id: str) -> Optional[np.ndarray]:
        cap = self._cameras.get(camera_id)
        return cap.read_latest_frame() if cap else None

    def stats(self, camera_id: str) -> Optional[CaptureStats]:
        cap = self._cameras.get(camera_id)
        return cap.get_stats() if cap else None

    def all_stats(self) -> dict[str, CaptureStats]:
        return {cid: cap.get_stats() for cid, cap in self._cameras.items()}

    def camera_ids(self) -> list[str]:
        return list(self._cameras.keys())

    def __contains__(self, camera_id: str) -> bool:
        return camera_id in self._cameras


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singletons
# ─────────────────────────────────────────────────────────────────────────────

# Default single-camera capture (used by pipeline.py)
video_capture = VideoCapture()

# Multi-camera manager (used when multiple streams are needed)
camera_manager = CameraManager()
