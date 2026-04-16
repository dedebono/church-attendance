"""
recognition.py — In-memory face embedding index with multi-embedding per user.

Algorithm
─────────
  All registered face embeddings are stored as rows in a single float32
  NumPy matrix of shape (N, 512).  Each row is L2-normalised, so cosine
  similarity reduces to a dot product:

      similarities = matrix @ query_vector          # (N,)

  This is a single BLAS SGEMV call — extremely fast on the CPU even for
  N = 100 000+ embeddings.

Multi-embedding per user
────────────────────────
  Each user stores 3–5 embeddings (different lighting, angles).
  `match()` computes similarity against ALL stored embeddings, takes the
  maximum per user, then picks the best user.  This uses argmax on the raw
  per-embedding similarities, then maps back to member_id.

Confidence bands
────────────────
  similarity ≥ high_threshold  → CERTAIN   (single match, skip re-check)
  similarity ≥ low_threshold   → UNCERTAIN (re-embed on next few frames)
  similarity <  low_threshold  → UNKNOWN

Thread safety
─────────────
  Reads (`match`) do NOT acquire the lock — they snapshot the current matrix
  reference atomically (CPython's GIL makes single pointer reads atomic).
  Writes (`_rebuild`, `add_embedding`, `remove_member`) take `_write_lock`
  and swap in a completely new (matrix, ids) pair atomically.  Readers that
  started before the swap finish against the old matrix safely.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np
from loguru import logger

from app.config import settings


# ─────────────────────────────────────────────────────────────────────────────
# Result types
# ─────────────────────────────────────────────────────────────────────────────

class MatchConfidence(Enum):
    CERTAIN   = auto()   # similarity ≥ high_threshold
    UNCERTAIN = auto()   # low_threshold ≤ similarity < high_threshold
    UNKNOWN   = auto()   # similarity < low_threshold


@dataclass
class MatchResult:
    """Result of matching one query embedding against the full index."""
    member_id:   Optional[str]          # None if UNKNOWN
    similarity:  float                  # Best cosine similarity [0, 1]
    confidence:  MatchConfidence        # Band classification
    all_scores:  dict[str, float] = field(default_factory=dict)  # member_id → best sim

    # ── Convenience properties ─────────────────────────────────────────
    @property
    def is_known(self) -> bool:
        return self.confidence in (MatchConfidence.CERTAIN, MatchConfidence.UNCERTAIN)

    @property
    def is_certain(self) -> bool:
        return self.confidence == MatchConfidence.CERTAIN


@dataclass
class IndexStats:
    """Snapshot of the current embedding index state."""
    total_embeddings: int
    total_members:    int
    embeddings_per_member_avg: float
    last_load_ms:     float
    last_reload_at:   Optional[str]    # ISO-8601 UTC
    high_threshold:   float
    low_threshold:    float


# ─────────────────────────────────────────────────────────────────────────────
# Embedding index
# ─────────────────────────────────────────────────────────────────────────────

class EmbeddingIndex:
    """
    In-memory face embedding index with multi-embedding-per-user support.

    Internal state (always swapped atomically as a tuple):
      _matrix  : ndarray  (N × 512)  — L2-normalised embeddings
      _ids     : list[str]           — member_id for each row (len = N)

    Thread-safety model:
      • _state is a Python tuple — reading a reference is GIL-atomic.
      • _write_lock prevents concurrent rebuilds/mutations.
      • Readers snapshot _state at the top of match(); mutations then swap
        in a fresh tuple — no lock needed during read.
    """

    # Confidence thresholds — can be overridden per-instance
    HIGH_THRESH: float = 0.70   # Certain match
    LOW_THRESH:  float = 0.60   # Possible match (= settings.similarity_threshold)

    def __init__(
        self,
        high_threshold: Optional[float] = None,
        low_threshold:  Optional[float] = None,
    ) -> None:
        # Atomic state tuple: (matrix | None, ids)
        self._state: tuple[Optional[np.ndarray], list[str]] = (None, [])
        self._write_lock = asyncio.Lock()

        # Tunable thresholds
        self._high_thresh = high_threshold or settings.recognition_high_threshold
        self._low_thresh  = low_threshold  or settings.similarity_threshold

        # Diagnostics
        self._last_load_ms:  float = 0.0
        self._last_reload_at: Optional[str] = None

    # ─────────────────────────────────────────────────────────────────────
    # Loading / reloading
    # ─────────────────────────────────────────────────────────────────────

    async def load(self) -> None:
        """
        (Re)build the index from MongoDB.  Safe to call multiple times.
        Blocks concurrent calls with _write_lock.
        """
        async with self._write_lock:
            from app.database import get_all_embeddings
            t0 = time.perf_counter()
            docs = await get_all_embeddings()
            self._state = self._build_state(docs)
            self._last_load_ms = (time.perf_counter() - t0) * 1000

            from datetime import datetime, timezone
            self._last_reload_at = datetime.now(timezone.utc).isoformat()

            matrix, ids = self._state
            n = len(ids)
            members = len(set(ids))
            logger.info(
                f"EmbeddingIndex loaded: {n} embeddings "
                f"for {members} members "
                f"in {self._last_load_ms:.1f} ms."
            )

    @staticmethod
    def _build_state(
        docs: list[dict],
    ) -> tuple[Optional[np.ndarray], list[str]]:
        """Build a (matrix, ids) pair from raw DB documents."""
        if not docs:
            return None, []

        raw = np.array(
            [doc["embedding"] for doc in docs],
            dtype=np.float32,
        )   # (N, 512)

        # Re-normalise defensively (values may have drifted during storage)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        matrix = (raw / norms).astype(np.float32)

        ids = [doc["member_id"] for doc in docs]
        return matrix, ids

    # ─────────────────────────────────────────────────────────────────────
    # Matching
    # ─────────────────────────────────────────────────────────────────────

    def match(self, query: np.ndarray) -> MatchResult:
        """
        Find the best-matching member for a query embedding.

        Parameters
        ──────────
        query  1-D float32 ndarray of shape (512,).
               Should already be L2-normalised (InsightFace does this);
               we re-normalise here defensively.

        Returns
        ───────
        MatchResult with confidence band and per-member score breakdown.

        Performance
        ───────────
        Single SGEMV: ~0.1 ms for 10 000 embeddings on bare CPU.
        """
        # Snapshot state atomically — no lock needed
        matrix, ids = self._state

        if matrix is None or len(ids) == 0:
            return MatchResult(
                member_id=None,
                similarity=0.0,
                confidence=MatchConfidence.UNKNOWN,
            )

        # Re-normalise query defensively
        q = query.astype(np.float32)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm

        # ── Vectorised cosine similarity (dot product on L2-normalised) ──
        sims: np.ndarray = matrix @ q   # (N,)

        # ── Aggregate per member: take the max similarity across all their
        #    embeddings (multi-embedding-per-user support) ─────────────────
        member_best: dict[str, float] = {}
        for idx, mid in enumerate(ids):
            s = float(sims[idx])
            if s > member_best.get(mid, -1.0):
                member_best[mid] = s

        # ── Pick the best member overall ──────────────────────────────────
        best_member = max(member_best, key=member_best.__getitem__)
        best_sim    = member_best[best_member]

        # ── Confidence band ───────────────────────────────────────────────
        if best_sim >= self._high_thresh:
            confidence = MatchConfidence.CERTAIN
        elif best_sim >= self._low_thresh:
            confidence = MatchConfidence.UNCERTAIN
        else:
            return MatchResult(
                member_id=None,
                similarity=round(best_sim, 6),
                confidence=MatchConfidence.UNKNOWN,
                all_scores={k: round(v, 4) for k, v in member_best.items()},
            )

        return MatchResult(
            member_id=best_member,
            similarity=round(best_sim, 6),
            confidence=confidence,
            all_scores={k: round(v, 4) for k, v in member_best.items()},
        )

    def match_top_k(
        self,
        query: np.ndarray,
        k: int = 5,
    ) -> list[MatchResult]:
        """
        Return the top-k member matches, sorted by similarity descending.
        Useful for admin disambiguation UI.
        """
        matrix, ids = self._state

        if matrix is None or not ids:
            return []

        q = query.astype(np.float32)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm

        sims: np.ndarray = matrix @ q

        # Per-member max aggregation
        member_best: dict[str, float] = {}
        for idx, mid in enumerate(ids):
            s = float(sims[idx])
            if s > member_best.get(mid, -1.0):
                member_best[mid] = s

        # Sort descending
        ranked = sorted(member_best.items(), key=lambda x: -x[1])[:k]

        results = []
        for mid, sim in ranked:
            if sim >= self._high_thresh:
                conf = MatchConfidence.CERTAIN
            elif sim >= self._low_thresh:
                conf = MatchConfidence.UNCERTAIN
            else:
                conf = MatchConfidence.UNKNOWN
            results.append(MatchResult(
                member_id=mid if conf != MatchConfidence.UNKNOWN else None,
                similarity=round(sim, 6),
                confidence=conf,
            ))
        return results

    # ─────────────────────────────────────────────────────────────────────
    # Incremental mutations
    # ─────────────────────────────────────────────────────────────────────

    async def add_embedding(
        self,
        member_id: str,
        embedding: np.ndarray,
    ) -> None:
        """
        Append a single embedding without a full DB reload.
        Thread-safe write — swaps in a new (matrix, ids) tuple.
        """
        vec = embedding.astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm

        async with self._write_lock:
            matrix, ids = self._state
            if matrix is None:
                new_matrix = vec.reshape(1, -1)
            else:
                new_matrix = np.vstack([matrix, vec.reshape(1, -1)])
            new_ids = ids + [member_id]
            self._state = (new_matrix, new_ids)

        logger.debug(
            f"EmbeddingIndex: added embedding for '{member_id}' "
            f"(total={len(self._state[1])})."
        )

    async def remove_member(self, member_id: str) -> int:
        """
        Remove ALL embeddings for a member from the in-memory index.
        Returns the number of rows removed.
        Should be called after deleting a member from MongoDB.
        """
        async with self._write_lock:
            matrix, ids = self._state
            if matrix is None or not ids:
                return 0

            keep = [i for i, mid in enumerate(ids) if mid != member_id]
            removed = len(ids) - len(keep)

            if removed == 0:
                return 0

            new_matrix = matrix[keep] if keep else None
            new_ids    = [ids[i] for i in keep]
            self._state = (new_matrix, new_ids)

        logger.info(
            f"EmbeddingIndex: removed {removed} embedding(s) for '{member_id}'."
        )
        return removed

    async def replace_member_embeddings(
        self,
        member_id:  str,
        embeddings: list[np.ndarray],
    ) -> None:
        """
        Replace all embeddings for a member with a fresh set.
        Used when re-enrolling a member.
        """
        # Remove existing, then append all new
        await self.remove_member(member_id)
        for emb in embeddings:
            await self.add_embedding(member_id, emb)
        logger.info(
            f"EmbeddingIndex: replaced embeddings for '{member_id}' "
            f"({len(embeddings)} vectors)."
        )

    # ─────────────────────────────────────────────────────────────────────
    # Introspection
    # ─────────────────────────────────────────────────────────────────────

    @property
    def size(self) -> int:
        """Total number of stored embedding vectors."""
        return len(self._state[1])

    @property
    def member_count(self) -> int:
        """Number of distinct members in the index."""
        return len(set(self._state[1]))

    def get_stats(self) -> IndexStats:
        """Return a serialisable stats snapshot."""
        _, ids = self._state
        n      = len(ids)
        unique = len(set(ids))
        return IndexStats(
            total_embeddings=n,
            total_members=unique,
            embeddings_per_member_avg=round(n / max(unique, 1), 2),
            last_load_ms=round(self._last_load_ms, 2),
            last_reload_at=self._last_reload_at,
            high_threshold=self._high_thresh,
            low_threshold=self._low_thresh,
        )

    def member_ids_in_index(self) -> list[str]:
        """Return a deduplicated list of member IDs currently in the index."""
        return list(dict.fromkeys(self._state[1]))   # preserves insertion order


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────

embedding_index = EmbeddingIndex()
