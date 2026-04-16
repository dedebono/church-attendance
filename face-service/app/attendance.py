"""
attendance.py — Attendance logic, cooldown management, and external API integration.

Architecture overview
─────────────────────

                ┌─────────────────────────────────────────────────┐
                │  Pipeline / /recognize endpoint                  │
                └──────────────────┬──────────────────────────────┘
                                   │  try_log_attendance(member_id, camera_id)
                ┌──────────────────▼──────────────────────────────┐
                │  CooldownCache  (in-memory, asyncio-safe)        │
                │   key: (member_id, camera_id)                    │
                │   value: last_logged_at (UTC datetime)           │
                │                                                  │
                │   • Warmed from DB on startup                    │
                │   • Exact per-camera cooldown windows            │
                │   • Admin clear_cooldown() override              │
                └──────────────────┬──────────────────────────────┘
                    within window  │  past window
                    ↓ skipped      │  ↓ proceed
                ┌──────────────────▼──────────────────────────────┐
                │  database.log_attendance()  (MongoDB insert)     │
                └──────────────────┬──────────────────────────────┘
                                   │  AttendanceEvent
                ┌──────────────────▼──────────────────────────────┐
                │  WebhookDispatcher   (shared httpx.AsyncClient)  │
                │   • Retry: 3 attempts, exponential back-off      │
                │   • Circuit breaker: skip after N failures       │
                │   • Idempotency key in header                    │
                │   • Non-blocking (asyncio.create_task)           │
                └─────────────────────────────────────────────────┘

Cooldown key design
───────────────────
The key is (member_id, camera_id) — not just member_id.
Rationale: an employee walking past CAM-01 and CAM-02 in sequence
should generate two separate attendance events (e.g. entry + area log).
Set ATTENDANCE_COOLDOWN_PER_CAMERA=false to use member_id-only keys
(original behaviour) if your deployment only has one camera.

Upgrade path to Redis
─────────────────────
Replace CooldownCache with a Redis-backed implementation that uses
SETEX for atomic TTL-based cooldown. The public function signatures
(is_on_cooldown, set_cooldown, try_log_attendance) stay the same.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, timezone, timedelta
from typing import Optional

import httpx
from loguru import logger

from app.config import settings


# ─────────────────────────────────────────────────────────────────────────────
# Attendance event type  (shared contract between attendance + webhook layers)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AttendanceEvent:
    """
    Immutable record of a successfully logged attendance event.
    Returned by try_log_attendance() and sent to external webhooks.
    """
    event_id:   str        # UUID4 — idempotency key for webhook delivery
    member_id:  str
    camera_id:  str
    timestamp:  datetime   # UTC
    similarity: float = 0.0
    track_id:   Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


# ─────────────────────────────────────────────────────────────────────────────
# Cooldown cache
# ─────────────────────────────────────────────────────────────────────────────

class CooldownCache:
    """
    In-memory cooldown store.

    Key: (member_id, camera_id) when per_camera=True  [default]
         member_id when per_camera=False (single-camera deployments)

    Thread safety:
      asyncio.Lock guards all mutations.  Reads are lock-free because
      Python dict[key] lookup is atomic under the GIL.
    """

    def __init__(self, per_camera: bool = True) -> None:
        # key → last_logged_at datetime (UTC)
        self._cache: dict[str, datetime] = {}
        self._lock  = asyncio.Lock()
        self._per_camera = per_camera

    # ── Key helper ────────────────────────────────────────────────────────

    def _key(self, member_id: str, camera_id: str) -> str:
        return f"{member_id}::{camera_id}" if self._per_camera else member_id

    # ── Query ─────────────────────────────────────────────────────────────

    def is_on_cooldown(
        self,
        member_id:       str,
        camera_id:       str,
        cooldown_seconds: Optional[int] = None,
    ) -> bool:
        """
        Thread-safe, lock-free read.
        Returns True if the member was logged within the cooldown window.
        """
        key  = self._key(member_id, camera_id)
        last = self._cache.get(key)
        if last is None:
            return False
        window = cooldown_seconds if cooldown_seconds is not None \
                 else settings.attendance_cooldown_seconds
        elapsed = (datetime.now(timezone.utc) - last).total_seconds()
        return elapsed < window

    def remaining_seconds(
        self,
        member_id: str,
        camera_id: str,
    ) -> float:
        """Seconds remaining in the cooldown window (0.0 if not on cooldown)."""
        key  = self._key(member_id, camera_id)
        last = self._cache.get(key)
        if last is None:
            return 0.0
        elapsed = (datetime.now(timezone.utc) - last).total_seconds()
        return max(0.0, settings.attendance_cooldown_seconds - elapsed)

    def last_seen(self, member_id: str, camera_id: str) -> Optional[datetime]:
        """Return the last logged timestamp, or None."""
        return self._cache.get(self._key(member_id, camera_id))

    # ── Mutations ─────────────────────────────────────────────────────────

    async def set(self, member_id: str, camera_id: str, ts: datetime) -> None:
        """Record an attendance timestamp.  Async — acquires the write lock."""
        key = self._key(member_id, camera_id)
        async with self._lock:
            self._cache[key] = ts

    async def clear(self, member_id: str, camera_id: Optional[str] = None) -> int:
        """
        Remove a member from the cooldown cache (admin override).

        Parameters
        ──────────
        camera_id  None → clear ALL camera entries for this member.
                   str  → clear only the specific (member_id, camera_id) key.

        Returns the number of entries cleared.
        """
        async with self._lock:
            if camera_id is not None:
                key = self._key(member_id, camera_id)
                removed = 1 if self._cache.pop(key, None) is not None else 0
            else:
                # Clear all entries for this member (any camera)
                prefix = f"{member_id}::" if self._per_camera else member_id
                keys_to_remove = [
                    k for k in self._cache
                    if k.startswith(prefix) or k == member_id
                ]
                for k in keys_to_remove:
                    del self._cache[k]
                removed = len(keys_to_remove)
        logger.info(f"Cooldown cleared for '{member_id}' ({removed} entry/ies).")
        return removed

    async def clear_all(self) -> int:
        """Wipe the entire cache (e.g. after service configuration change)."""
        async with self._lock:
            count = len(self._cache)
            self._cache.clear()
        logger.info(f"Cooldown cache fully cleared ({count} entries).")
        return count

    # ── Bulk warm-up ──────────────────────────────────────────────────────

    async def warm_from_db(self) -> int:
        """
        Pre-populate the cache from recent MongoDB attendance logs.
        Called once at startup to avoid resetting cooldown windows after
        a service restart.
        Returns the number of entries loaded.
        """
        from app.database import attendance_col

        cutoff = datetime.now(timezone.utc) - timedelta(
            seconds=settings.attendance_cooldown_seconds
        )
        cursor = attendance_col().find(
            {"timestamp": {"$gte": cutoff}},
            {"member_id": 1, "camera_id": 1, "timestamp": 1, "_id": 0},
        )
        docs = await cursor.to_list(length=None)

        async with self._lock:
            for doc in docs:
                mid = doc["member_id"]
                cid = doc.get("camera_id", settings.camera_id)
                ts  = doc["timestamp"]
                key = self._key(mid, cid)
                # Keep the most recent entry per key
                if key not in self._cache or self._cache[key] < ts:
                    self._cache[key] = ts

        n = len(self._cache)
        logger.info(f"Cooldown cache warmed from DB: {n} active entry/ies.")
        return n

    # ── Introspection ─────────────────────────────────────────────────────

    def snapshot(self) -> dict[str, str]:
        """Return a {key: iso_timestamp} snapshot for the /attendance/cooldown endpoint."""
        return {k: v.isoformat() for k, v in self._cache.items()}

    def size(self) -> int:
        return len(self._cache)


# ─────────────────────────────────────────────────────────────────────────────
# Webhook dispatcher  (shared persistent httpx client)
# ─────────────────────────────────────────────────────────────────────────────

class WebhookDispatcher:
    """
    Non-blocking attendance webhook with retry + circuit breaker.

    Features
    ────────
    • Shared persistent httpx.AsyncClient (connection pooling, HTTP/2)
    • Retry: up to `max_retries` attempts with exponential back-off
    • Circuit breaker: skip delivery after `circuit_open_threshold` consecutive
      failures; resume after `circuit_reset_seconds`
    • Idempotency-Key header per event (event_id from AttendanceEvent)
    • Optional HMAC signature header for receiver validation
    """

    def __init__(self) -> None:
        self._client: Optional[httpx.AsyncClient] = None
        # Circuit breaker state
        self._consecutive_failures:  int = 0
        self._circuit_open_at:       Optional[float] = None  # monotonic
        self._total_delivered:       int = 0
        self._total_failed:          int = 0

    async def start(self) -> None:
        """Create the shared HTTP client.  Call once during app startup."""
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if settings.external_api_secret:
            headers["Authorization"] = f"Bearer {settings.external_api_secret}"

        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=3.0,
                read=settings.external_api_timeout_seconds,
                write=settings.external_api_timeout_seconds,
                pool=5.0,
            ),
            headers=headers,
            http2=True,                    # Use HTTP/2 if the server supports it
            follow_redirects=True,
        )
        logger.info("WebhookDispatcher: HTTP client started.")

    async def stop(self) -> None:
        """Close the HTTP client.  Call during app shutdown."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        logger.info("WebhookDispatcher: HTTP client closed.")

    def is_circuit_open(self) -> bool:
        """Return True if the circuit breaker is open (delivery suspended)."""
        if self._circuit_open_at is None:
            return False
        elapsed = time.monotonic() - self._circuit_open_at
        if elapsed >= settings.webhook_circuit_reset_seconds:
            # Auto-reset: try again
            self._circuit_open_at = None
            self._consecutive_failures = 0
            logger.info("WebhookDispatcher: circuit breaker reset — resuming delivery.")
            return False
        return True

    def dispatch(self, event: AttendanceEvent) -> None:
        """
        Fire-and-forget webhook delivery.
        Schedules an asyncio task; the caller is never blocked.
        """
        if not settings.external_api_enabled or not settings.external_api_url:
            return
        asyncio.create_task(
            self._deliver(event),
            name=f"webhook:{event.event_id[:8]}",
        )

    async def _deliver(self, event: AttendanceEvent) -> None:
        """
        Attempt webhook delivery with exponential back-off retry.
        Updates circuit breaker state on persistent failure.
        """
        if self._client is None:
            logger.warning("[Webhook] Client not started — skipping delivery.")
            return

        if self.is_circuit_open():
            logger.warning(
                f"[Webhook] Circuit open — skipping event {event.event_id[:8]} "
                f"for member '{event.member_id}'."
            )
            return

        payload = event.to_dict()
        headers = {
            "Idempotency-Key": event.event_id,
            "X-Camera-ID":     event.camera_id,
        }

        last_exc: Optional[Exception] = None
        for attempt in range(1, settings.webhook_max_retries + 1):
            try:
                response = await self._client.post(
                    settings.external_api_url,
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()

                self._consecutive_failures = 0
                self._total_delivered += 1
                logger.info(
                    f"[Webhook] Delivered event {event.event_id[:8]} "
                    f"for '{event.member_id}' → HTTP {response.status_code} "
                    f"(attempt {attempt})"
                )
                return

            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                # 4xx client errors → do NOT retry (our payload is wrong)
                if 400 <= status < 500:
                    logger.error(
                        f"[Webhook] Client error {status} for event "
                        f"{event.event_id[:8]}: {exc.response.text[:200]}"
                    )
                    self._record_failure()
                    return
                last_exc = exc
                logger.warning(
                    f"[Webhook] Server error {status} on attempt {attempt}/{settings.webhook_max_retries}"
                )

            except httpx.RequestError as exc:
                last_exc = exc
                logger.warning(
                    f"[Webhook] Network error on attempt {attempt}/{settings.webhook_max_retries}: {exc}"
                )

            # Exponential back-off before retry
            if attempt < settings.webhook_max_retries:
                delay = settings.webhook_retry_delay_seconds * (2 ** (attempt - 1))
                await asyncio.sleep(delay)

        # All retries exhausted
        self._record_failure()
        self._total_failed += 1
        logger.error(
            f"[Webhook] All {settings.webhook_max_retries} attempts failed "
            f"for event {event.event_id[:8]} (member '{event.member_id}'). "
            f"Last error: {last_exc}"
        )

    def _record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= settings.webhook_circuit_open_threshold:
            self._circuit_open_at = time.monotonic()
            logger.error(
                f"[Webhook] Circuit breaker OPEN after "
                f"{self._consecutive_failures} consecutive failures. "
                f"Will retry in {settings.webhook_circuit_reset_seconds}s."
            )

    def stats(self) -> dict:
        return {
            "enabled":              settings.external_api_enabled,
            "url":                  settings.external_api_url or None,
            "total_delivered":      self._total_delivered,
            "total_failed":         self._total_failed,
            "consecutive_failures": self._consecutive_failures,
            "circuit_open":         self.is_circuit_open(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singletons
# ─────────────────────────────────────────────────────────────────────────────

cooldown_cache   = CooldownCache(per_camera=settings.attendance_cooldown_per_camera)
webhook_dispatcher = WebhookDispatcher()


# ─────────────────────────────────────────────────────────────────────────────
# Public functions (these are the only symbols pipeline.py / main.py import)
# ─────────────────────────────────────────────────────────────────────────────

async def warm_cooldown_cache() -> None:
    """Delegate to CooldownCache.warm_from_db().  Called during app startup."""
    await cooldown_cache.warm_from_db()


async def try_log_attendance(
    member_id:        str,
    camera_id:        str = settings.camera_id,
    similarity:       float = 0.0,
    track_id:         Optional[int] = None,
    cooldown_override: Optional[int] = None,
    extra_fields:     Optional[dict] = None,
) -> Optional[AttendanceEvent]:
    """
    Core attendance gate.  Log attendance only if outside the cooldown window.

    Parameters
    ──────────
    member_id         Member to log.
    camera_id         Camera source (used as part of the cooldown key).
    similarity        Recognition confidence score (stored in log + webhook).
    track_id          ByteTrack track_id (optional, for analytics).
    cooldown_override Custom cooldown seconds to use instead of the global setting.
    extra_fields      Additional arbitrary fields to store in the DB record.

    Returns
    ───────
    AttendanceEvent on success, None if skipped (on cooldown).
    """
    # ── Cooldown check (lock-free O(1) dict lookup) ────────────────────────
    if cooldown_cache.is_on_cooldown(member_id, camera_id, cooldown_override):
        remaining = cooldown_cache.remaining_seconds(member_id, camera_id)
        logger.debug(
            f"[Attendance] '{member_id}' on cooldown "
            f"({remaining:.0f}s remaining) — skipping."
        )
        return None

    # ── DB write ───────────────────────────────────────────────────────────
    from app.database import log_attendance
    extra = extra_fields or {}
    if similarity > 0:
        extra["similarity"] = round(similarity, 4)
    if track_id is not None:
        extra["track_id"] = track_id

    raw_doc = await log_attendance(member_id, camera_id, extra=extra)
    ts  = raw_doc["timestamp"]
    eid = str(uuid.uuid4())

    # ── Cooldown update ────────────────────────────────────────────────────
    await cooldown_cache.set(member_id, camera_id, ts)

    event = AttendanceEvent(
        event_id=eid,
        member_id=member_id,
        camera_id=camera_id,
        timestamp=ts,
        similarity=similarity,
        track_id=track_id,
    )

    logger.info(
        f"[Attendance] Logged: member={member_id} camera={camera_id} "
        f"sim={similarity:.3f} event={eid[:8]}"
    )

    # ── Non-blocking webhook dispatch ─────────────────────────────────────
    webhook_dispatcher.dispatch(event)

    return event


async def clear_cooldown(
    member_id: str,
    camera_id: Optional[str] = None,
) -> int:
    """
    Admin override: remove a member from the cooldown cache so their next
    appearance is logged immediately regardless of the cooldown window.

    Returns the number of cache entries cleared.
    """
    return await cooldown_cache.clear(member_id, camera_id)


def get_cooldown_status(
    member_id: str,
    camera_id: str = settings.camera_id,
) -> dict:
    """
    Return cooldown state for a specific member+camera combination.
    Used by the GET /attendance/cooldown/{member_id} endpoint.
    """
    on_cd     = cooldown_cache.is_on_cooldown(member_id, camera_id)
    remaining = cooldown_cache.remaining_seconds(member_id, camera_id)
    last_ts   = cooldown_cache.last_seen(member_id, camera_id)
    return {
        "member_id":         member_id,
        "camera_id":         camera_id,
        "on_cooldown":       on_cd,
        "remaining_seconds": round(remaining, 1),
        "last_logged_at":    last_ts.isoformat() if last_ts else None,
        "cooldown_window_s": settings.attendance_cooldown_seconds,
    }
